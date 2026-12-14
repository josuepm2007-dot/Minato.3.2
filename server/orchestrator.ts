import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { AgentTools, CodingAgent } from './agent.ts';
import {
  formatAttachmentsForPrompt,
  type UploadAnalyzerStore,
} from './fileAnalyzer.ts';
import { generateMediaImage } from './media.ts';
import {
  buildAgentExecutionDag,
  MultiAgentMessageBus,
} from './orchestrator/messageBus.ts';
import { detectRoundContradictions as detectStackContradictions } from './orchestrator/contradictions.ts';
import type { ProviderRegistry } from './providers.ts';
import { SmartModelRouter } from './router.ts';
import type { StudioStore } from './studioStore.ts';
import type { MinatoAutonomousSupervisor } from './supervisor.ts';
import type { TaskContinuityManager } from './taskContinuity.ts';
import type {
  AgentProfile,
  AgentRunStatus,
  AgentToolExecutionLog,
  AiErrorCategory,
  CoordinationMode,
  GlobalAgentExecution,
  GlobalChatMode,
  GlobalChatRound,
  GlobalChatRun,
  GlobalLiveNote,
  IntelligenceIncidentRecord,
  ManualAgentOverride,
  MemoryScope,
  RecoveryEvent,
  RoutingAssignment,
  TaskCheckpointRecord,
  TaskRecord,
  TokenUsageBreakdown,
} from './types.ts';
import { classifyAiError, UsageTracker } from './usageTracker.ts';
import type { WorkspaceManager } from './workspace.ts';

export interface GlobalChatRunInput {
  sessionId?: string;
  instruction: string;
  agentIds: string[];
  mode: GlobalChatMode;
  coordinationMode?: CoordinationMode;
  allowWorkspaceWrite?: boolean;
  autoSelectAgents?: boolean;
  manualOverrides?: ManualAgentOverride[];
  maxRounds: number;
  orchestratorProvider?: string;
  orchestratorModel?: string;
  allowPaid?: boolean;
  attachmentIds?: string[];
  documentIds?: string[];
  projectPath?: string;
  memoryScopes?: MemoryScope[];
  allowDuplicate?: boolean;
}

export type GlobalChatEvent =
  | { event: 'run_started'; run: GlobalChatRun; taskId: string }
  | {
      event: 'routing_assignments';
      runId: string;
      assignments: RoutingAssignment[];
      complexityLevel: 'simple' | 'moderate' | 'complex';
      rationale: string;
    }
  | { event: 'orchestrator_plan'; runId: string; plan: string; tasks: Record<string, string> }
  | { event: 'round_start'; runId: string; roundNumber: number }
  | {
      event: 'agent_status';
      runId: string;
      roundNumber: number;
      agentId: string;
      status: AgentRunStatus;
      progress: number;
      providerName: string;
      modelId: string;
      task?: string;
      error?: string;
      routingReason?: string;
      diversityApplied?: boolean;
    }
  | {
      event: 'agent_tool';
      runId: string;
      roundNumber: number;
      agentId: string;
      log: AgentToolExecutionLog;
    }
  | {
      event: 'recovery_event';
      runId: string;
      roundNumber: number;
      agentId: string;
      recovery: RecoveryEvent;
    }
  | {
      event: 'supervisor_event';
      runId: string;
      incident: IntelligenceIncidentRecord;
      message: string;
    }
  | {
      event: 'checkpoint_saved';
      runId: string;
      checkpointId: string;
      currentRound: number;
      status: TaskCheckpointRecord['status'];
    }
  | {
      event: 'agent_delta';
      runId: string;
      roundNumber: number;
      agentId: string;
      delta: string;
    }
  | {
      event: 'agent_done';
      runId: string;
      roundNumber: number;
      execution: GlobalAgentExecution;
    }
  | { event: 'live_note'; runId: string; note: GlobalLiveNote }
  | { event: 'contradictions'; runId: string; roundNumber: number; items: string[] }
  | { event: 'usage_update'; runId: string; usageTotals: TokenUsageBreakdown }
  | { event: 'synthesis_start'; runId: string; provider: string; model: string }
  | { event: 'synthesis_delta'; runId: string; delta: string }
  | { event: 'run_done'; run: GlobalChatRun };

interface ActiveRunControl {
  run: GlobalChatRun;
  taskId: string;
  masterAbort: AbortController;
  agentAborts: Map<string, AbortController>;
  userCancelledRun: boolean;
  userCancelledAgents: Set<string>;
  timedOutAgents: Set<string>;
  callCount: number;
  maxCalls: number;
}

async function runWithConcurrency<T>(
  items: T[],
  concurrency: number,
  worker: (item: T) => Promise<void>
): Promise<void> {
  const limit = Math.max(1, concurrency);
  let cursor = 0;
  const runners = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (cursor < items.length) {
      const idx = cursor++;
      await worker(items[idx]);
    }
  });
  await Promise.all(runners);
}

function stripThinkAndExtractJson(raw: string): Record<string, unknown> | null {
  const cleaned = String(raw || '')
    .replace(/<think>[\s\S]*?<\/think>/gi, '')
    .trim();
  if (!cleaned) return null;
  const fenceMatches = cleaned.matchAll(/```(?:json)?\s*([\s\S]*?)\s*```/g);
  for (const m of fenceMatches) {
    try {
      return JSON.parse(m[1].trim()) as Record<string, unknown>;
    } catch {
      // continue
    }
  }
  const start = cleaned.indexOf('{');
  const end = cleaned.lastIndexOf('}');
  if (start !== -1 && end > start) {
    try {
      return JSON.parse(cleaned.slice(start, end + 1)) as Record<string, unknown>;
    } catch {
      return null;
    }
  }
  return null;
}

function tryParseRelaxedJson(rawText: string): Record<string, unknown> | null {
  const cleaned = String(rawText || '')
    .trim()
    .replace(/,\s*([}\]])/g, '$1');
  if (!cleaned) return null;
  try {
    const parsed = JSON.parse(cleaned);
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

function isLikelyRelativeFilePath(candidate: string): string | null {
  let clean = String(candidate || '')
    .trim()
    .replace(/^['"`(<[]+|[`'")>:\]]+$/g, '')
    .replace(/^\.\//, '');
  if (!clean || clean.includes('..') || clean.startsWith('/') || clean.includes('://')) {
    return null;
  }
  if (!/^[A-Za-z0-9_.\-/]+$/.test(clean)) return null;
  if (!/\.[A-Za-z0-9]{1,8}$/.test(clean)) return null;
  return clean;
}

function inferPathFromCodeBlockContext(
  beforeText: string,
  fenceMeta: string,
  codeBody: string
): string | null {
  const metaParts = fenceMeta.split(/[\s:]+/).filter(Boolean);
  for (const part of metaParts.slice(1)) {
    const valid = isLikelyRelativeFilePath(part);
    if (valid) return valid;
  }
  if (fenceMeta.includes(':')) {
    const afterColon = fenceMeta.slice(fenceMeta.indexOf(':') + 1);
    const valid = isLikelyRelativeFilePath(afterColon);
    if (valid) return valid;
  }

  const firstLines = codeBody
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .slice(0, 2);
  for (const fl of firstLines) {
    const commentMatch = fl.match(
      /^(?:<!--|\/\*|\/\/|#)\s*([A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)*\.[A-Za-z0-9]{1,8})\s*(?:-->|\*\/)?$/
    );
    if (commentMatch) {
      const valid = isLikelyRelativeFilePath(commentMatch[1]);
      if (valid) return valid;
    }
  }

  const lines = beforeText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !/^[-*_]{3,}$/.test(l) && !l.startsWith('```'))
    .slice(-4);
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i];
    const backtickMatches = Array.from(line.matchAll(/`([^`]+)`/g));
    for (const bm of backtickMatches.reverse()) {
      const valid = isLikelyRelativeFilePath(bm[1]);
      if (valid) return valid;
    }
    const plainMatch = line.match(
      /(?:^|\s|[*#:-])([A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)*\.[A-Za-z0-9]{1,8})(?=$|[\s*:)`])/
    );
    if (plainMatch) {
      const valid = isLikelyRelativeFilePath(plainMatch[1]);
      if (valid) return valid;
    }
  }

  return null;
}

export function extractMinatoActions(
  raw: string,
  allowMarkdownFallback = false
): {
  folders: string[];
  files: Array<{ path: string; action: 'create' | 'modify'; content: string }>;
  memory?: { title: string; content: string; tags?: string[] };
} | null {
  const folderSet = new Set<string>();
  const fileMap = new Map<
    string,
    { path: string; action: 'create' | 'modify'; content: string }
  >();
  let memory: { title: string; content: string; tags?: string[] } | undefined;

  const consumeActionObject = (obj: Record<string, unknown>) => {
    if (Array.isArray(obj.folders)) {
      for (const f of obj.folders) {
        const cleanFolder = String(f || '').trim().replace(/^\/+/, '');
        if (cleanFolder) folderSet.add(cleanFolder);
      }
    }
    if (Array.isArray(obj.files)) {
      for (const item of obj.files) {
        if (!item || typeof item !== 'object') continue;
        const fObj = item as Record<string, unknown>;
        const rel = String(fObj.path || '').trim().replace(/^\.\//, '');
        const content = typeof fObj.content === 'string' ? fObj.content : '';
        const action =
          String(fObj.action || 'modify').toLowerCase() === 'create'
            ? 'create'
            : 'modify';
        if (rel) {
          fileMap.set(rel, { path: rel, action, content });
        }
      }
    }
    const memRaw =
      obj.memory && typeof obj.memory === 'object'
        ? (obj.memory as Record<string, unknown>)
        : null;
    if (
      memRaw &&
      typeof memRaw.title === 'string' &&
      typeof memRaw.content === 'string'
    ) {
      memory = {
        title: memRaw.title.trim(),
        content: memRaw.content.trim(),
        tags: Array.isArray(memRaw.tags) ? memRaw.tags.map(String) : undefined,
      };
    }
  };

  // 1. Parse all ```minato-actions blocks
  const actionRegex = /```minato-actions\s*([\s\S]*?)\s*```/gi;
  for (const match of raw.matchAll(actionRegex)) {
    const parsed = tryParseRelaxedJson(match[1]);
    if (parsed) consumeActionObject(parsed);
  }

  // 2. Also inspect ```json blocks that explicitly look like minato action payloads
  if (fileMap.size === 0) {
    const jsonRegex = /```json\s*([\s\S]*?)\s*```/gi;
    for (const match of raw.matchAll(jsonRegex)) {
      const parsed = tryParseRelaxedJson(match[1]);
      if (parsed && (Array.isArray(parsed.files) || Array.isArray(parsed.folders))) {
        consumeActionObject(parsed);
      }
    }
  }

  // 3. Fallback: extract named fenced code blocks when LLM omitted minato-actions wrapper
  if (allowMarkdownFallback && fileMap.size === 0) {
    const fenceRegex = /(?:^|\r?\n)```([^\r\n`]*)\r?\n([\s\S]*?)\r?\n```(?=\r?\n|$)/g;
    const unnamedCandidates: Array<{ lang: string; body: string }> = [];
    let lastFenceEnd = 0;
    for (const match of raw.matchAll(fenceRegex)) {
      const matchStart = match.index || 0;
      const beforeStart = Math.max(lastFenceEnd, matchStart - 450);
      const beforeText = raw.slice(beforeStart, matchStart);
      lastFenceEnd = matchStart + match[0].length;

      const fenceMeta = (match[1] || '').trim();
      const lang = fenceMeta.split(/[\s:]/)[0]?.toLowerCase() || '';
      if (
        lang === 'minato-actions' ||
        lang === 'bash' ||
        lang === 'sh' ||
        lang === 'shell' ||
        lang === 'console' ||
        lang === 'diff'
      ) {
        continue;
      }
      const codeBody = match[2] || '';
      if (!codeBody.trim()) continue;
      const inferredPath = inferPathFromCodeBlockContext(
        beforeText,
        fenceMeta,
        codeBody
      );
      if (inferredPath) {
        fileMap.set(inferredPath, {
          path: inferredPath,
          action: 'create',
          content: codeBody,
        });
      } else {
        unnamedCandidates.push({ lang, body: codeBody });
      }
    }

    // Secondary inference for unnamed html/css/js fences when generating a web app
    const hasHtmlAlready = Array.from(fileMap.keys()).some((p) =>
      /\.html?$/i.test(p)
    );
    if (!hasHtmlAlready) {
      const htmlCand = unnamedCandidates.find(
        (c) =>
          (c.lang === 'html' || c.lang === 'htm') &&
          (/<!doctype\s+html/i.test(c.body) || /<html[\s>]/i.test(c.body))
      );
      if (htmlCand) {
        fileMap.set('index.html', {
          path: 'index.html',
          action: 'create',
          content: htmlCand.body,
        });
      }
    }

    const htmlEntry = Array.from(fileMap.values()).find((f) =>
      /\.html?$/i.test(f.path)
    );
    let expectedCssPath = 'styles.css';
    let expectedJsPath = 'app.js';
    if (htmlEntry) {
      const htmlDir = path.posix.dirname(htmlEntry.path);
      const prefixDir = htmlDir && htmlDir !== '.' ? `${htmlDir}/` : '';
      const cssRef = htmlEntry.content.match(
        /<link[^>]+href=["'](?:\.\/)?([^"'?#>]+\.css)["']/i
      );
      if (cssRef?.[1]) {
        const cleanCss = isLikelyRelativeFilePath(
          cssRef[1].startsWith('/') ? cssRef[1].slice(1) : `${prefixDir}${cssRef[1]}`
        );
        if (cleanCss) expectedCssPath = cleanCss;
      } else if (prefixDir) {
        expectedCssPath = `${prefixDir}styles.css`;
      }

      const jsRef = htmlEntry.content.match(
        /<script[^>]+src=["'](?:\.\/)?([^"'?#>]+\.js)["']/i
      );
      if (jsRef?.[1]) {
        const cleanJs = isLikelyRelativeFilePath(
          jsRef[1].startsWith('/') ? jsRef[1].slice(1) : `${prefixDir}${jsRef[1]}`
        );
        if (cleanJs) expectedJsPath = cleanJs;
      } else if (prefixDir) {
        expectedJsPath = `${prefixDir}app.js`;
      }
    }

    if (!Array.from(fileMap.keys()).some((p) => /\.css$/i.test(p))) {
      const cssCand = unnamedCandidates.find(
        (c) => c.lang === 'css' && c.body.includes('{') && c.body.includes('}')
      );
      if (cssCand) {
        fileMap.set(expectedCssPath, {
          path: expectedCssPath,
          action: 'create',
          content: cssCand.body,
        });
      }
    }

    if (!Array.from(fileMap.keys()).some((p) => /\.(m?js|ts)$/i.test(p))) {
      const jsCand = unnamedCandidates.find(
        (c) =>
          (c.lang === 'js' || c.lang === 'javascript') &&
          c.body.trim().length > 20
      );
      if (jsCand) {
        fileMap.set(expectedJsPath, {
          path: expectedJsPath,
          action: 'create',
          content: jsCand.body,
        });
      }
    }
  }

  if (folderSet.size === 0 && fileMap.size === 0 && !memory) {
    return null;
  }
  return {
    folders: Array.from(folderSet),
    files: Array.from(fileMap.values()),
    memory,
  };
}

function compactTextForBudget(text: string, maxChars: number): string {
  const clean = String(text || '').trim();
  if (!clean || clean.length <= maxChars) return clean;
  if (maxChars <= 200) return clean.slice(0, Math.max(0, maxChars));
  const headLen = Math.floor(maxChars * 0.68);
  const tailLen = Math.max(80, maxChars - headLen - 64);
  return `${clean.slice(0, headLen)}\n\n... [resumido por límite de tokens] ...\n\n${clean.slice(-tailLen)}`;
}

function isPayloadOrRateLimitError(msg: string): boolean {
  const lower = String(msg || '').toLowerCase();
  return (
    lower.includes('413') ||
    lower.includes('429') ||
    lower.includes('tpm') ||
    lower.includes('tokens per minute') ||
    lower.includes('request too large') ||
    lower.includes('payload too large') ||
    lower.includes('solicitud demasiado extensa') ||
    lower.includes('rate_limit') ||
    lower.includes('context_length')
  );
}

export class GlobalOrchestrator {
  private providers: ProviderRegistry;
  private studioStore: StudioStore;
  private workspace: WorkspaceManager;
  private uploadStore: UploadAnalyzerStore;
  private usageTracker: UsageTracker;
  private smartRouter: SmartModelRouter;
  private supervisor?: MinatoAutonomousSupervisor;
  private continuity?: TaskContinuityManager;
  private messageBus = new MultiAgentMessageBus();
  private activeRuns = new Map<string, ActiveRunControl>();

  constructor(
    providers: ProviderRegistry,
    studioStore: StudioStore,
    workspace: WorkspaceManager,
    uploadStore: UploadAnalyzerStore,
    usageTracker?: UsageTracker,
    smartRouter?: SmartModelRouter,
    options?: {
      supervisor?: MinatoAutonomousSupervisor;
      continuity?: TaskContinuityManager;
    }
  ) {
    this.providers = providers;
    this.studioStore = studioStore;
    this.workspace = workspace;
    this.uploadStore = uploadStore;
    this.usageTracker =
      usageTracker || providers.getUsageTracker() || new UsageTracker();
    if (!providers.getUsageTracker()) {
      providers.setUsageTracker(this.usageTracker);
    }
    this.smartRouter =
      smartRouter || new SmartModelRouter(providers, this.usageTracker);
    this.supervisor = options?.supervisor;
    this.continuity = options?.continuity;
  }

  getUsageTracker(): UsageTracker {
    return this.usageTracker;
  }

  getSmartRouter(): SmartModelRouter {
    return this.smartRouter;
  }

  getMessageBus(): MultiAgentMessageBus {
    return this.messageBus;
  }

  getSupervisor(): MinatoAutonomousSupervisor | undefined {
    return this.supervisor;
  }

  getContinuity(): TaskContinuityManager | undefined {
    return this.continuity;
  }

  getActiveRun(runId: string): GlobalChatRun | undefined {
    return this.activeRuns.get(runId)?.run;
  }

  cancelRun(runId: string, agentId?: string, byUser = true): boolean {
    const ctrl = this.activeRuns.get(runId);
    if (!ctrl) return false;
    if (agentId) {
      if (byUser) ctrl.userCancelledAgents.add(agentId);
      const agentCtrl = ctrl.agentAborts.get(agentId);
      if (agentCtrl) {
        agentCtrl.abort();
        return true;
      }
      return false;
    }
    if (byUser) ctrl.userCancelledRun = true;
    ctrl.masterAbort.abort();
    ctrl.run.status = 'cancelled';
    const task = this.studioStore.getTask(ctrl.taskId);
    if (task && task.status === 'running') {
      this.studioStore.upsertTask({
        ...task,
        status: 'cancelled',
        finishedAt: new Date().toISOString(),
        durationMs: Date.now() - Date.parse(task.startedAt),
        error: byUser
          ? 'Cancelado manualmente por el usuario.'
          : 'Ejecución interrumpida internamente.',
      });
    }
    if (this.continuity) {
      this.continuity.saveCheckpoint({
        taskId: ctrl.taskId,
        run: ctrl.run,
        currentRound: Math.max(1, ctrl.run.rounds.length),
        status: byUser ? 'user_cancelled' : 'interrupted',
        completedAgentIds: [],
        failedAgentIds: [],
        cancelledByUser: byUser,
      });
    }
    return true;
  }

  addLiveNote(runId: string, content: string): GlobalLiveNote | null {
    const ctrl = this.activeRuns.get(runId);
    if (!ctrl) return null;
    const note: GlobalLiveNote = {
      id: `note-${crypto.randomUUID().slice(0, 8)}`,
      role: 'user',
      content: content.trim(),
      createdAt: new Date().toISOString(),
    };
    ctrl.run.liveNotes.push(note);
    return note;
  }

  private resolveOrchestratorTarget(
    preferredProvider: string | undefined,
    preferredModel: string | undefined,
    freeModeOnly: boolean,
    allowPaid: boolean
  ): { provider: string; model: string } {
    const available = this.providers.availableProviders();
    if (available.length === 0) {
      throw new Error(
        'No hay proveedores disponibles para ejecutar el Orquestador de Chat Global.'
      );
    }
    const candidates = preferredProvider ? [preferredProvider, ...available] : available;
    for (const candidate of candidates) {
      if (!available.includes(candidate)) continue;
      if (this.usageTracker.isProviderKeyInvalid(candidate)) continue;
      const cfg = this.providers.get(candidate);
      if (!cfg) continue;
      const model =
        candidate === preferredProvider && preferredModel?.trim()
          ? preferredModel.trim()
          : cfg.model;
      try {
        this.providers.checkFreeModeCompliance(candidate, model, freeModeOnly, allowPaid);
        return { provider: candidate, model };
      } catch {
        if (candidate === preferredProvider && preferredProvider) {
          throw new Error(
            `El proveedor orquestador "${candidate}" (${model}) no cumple con el Modo Gratis activo.`
          );
        }
      }
    }
    throw new Error(
      'Ningún proveedor activo cumple con el Modo Gratis actual. Configura un proveedor gratuito (Groq, Gemini, OpenRouter :free, Pollinations, Ollama) o desactiva el Modo Gratis.'
    );
  }

  private buildWorkspaceContext(instruction: string, projectPath: string): string {
    const targetRoot = projectPath || this.workspace.getActivePath();
    if (!targetRoot) return '';
    try {
      const entries = this.workspace.listFiles('', targetRoot, 120);
      if (entries.length === 0) return '';
      const codingAgent = new CodingAgent(this.workspace, this.providers);
      const relevant = codingAgent.selectRelevantFiles(instruction, 10);
      return JSON.stringify(
        {
          project: targetRoot,
          tree: entries.map((e) => e.path),
          files: relevant.map((f) => ({
            path: f.path,
            content: f.content.slice(0, 6000),
          })),
        },
        null,
        2
      );
    } catch {
      return '';
    }
  }

  private async runAuditorToolchain(
    projectPath: string,
    agent: AgentProfile,
    allowExecTests: boolean
  ): Promise<{ contextReport: string; logs: AgentToolExecutionLog[]; hasErrors: boolean }> {
    const logs: AgentToolExecutionLog[] = [];
    if (!projectPath || !fs.existsSync(projectPath)) {
      return {
        contextReport:
          'No hay un proyecto activo en el workspace para inspección directa; audita únicamente la coherencia lógica, seguridad y requisitos del plan.',
        logs,
        hasErrors: false,
      };
    }

    const tools = new AgentTools(projectPath);
    let hasErrors = false;
    const sections: string[] = [];

    if (agent.allowedTools.includes('code_diagnostics')) {
      const diag = await tools.analyzeCode(this.workspace);
      const errCount = diag.issues.filter((i) => i.severity !== 'warning').length;
      if (errCount > 0) hasErrors = true;
      const log: AgentToolExecutionLog = {
        id: `tool-${crypto.randomUUID().slice(0, 8)}`,
        timestamp: new Date().toISOString(),
        agentId: agent.id,
        agentName: agent.name,
        tool: 'code_diagnostics',
        target: path.basename(projectPath),
        status: errCount > 0 ? 'error' : 'ok',
        summary: `Analizados ${diag.checked_files} archivo(s): ${errCount} error(es), ${diag.issues.length - errCount} advertencia(s).`,
      };
      logs.push(log);
      this.workspace.emitActivity({
        type: 'diagnostics',
        agentId: agent.id,
        agentName: agent.name,
        status: errCount > 0 ? 'error' : 'ok',
        message: log.summary,
      });
      sections.push(
        `DIAGNÓSTICO ESTÁTICO REAL (${diag.checked_files} archivos revisados):\n${
          diag.issues.length === 0
            ? 'Sin errores de sintaxis ni patrones críticos detectados.'
            : diag.issues
                .slice(0, 30)
                .map(
                  (i) =>
                    `- [${(i.severity || 'error').toUpperCase()}] ${i.file}:${i.line} — ${i.message}`
                )
                .join('\n')
        }`
      );
    }

    if (allowExecTests) {
      const hasPkg = fs.existsSync(path.join(projectPath, 'package.json'));
      const hasTestsDir = fs.existsSync(path.join(projectPath, 'tests'));
      if (hasTestsDir || hasPkg) {
        try {
          const testRes = await tools.runControlledAction('tests', true);
          if (!testRes.ok) hasErrors = true;
          const tLog: AgentToolExecutionLog = {
            id: `tool-${crypto.randomUUID().slice(0, 8)}`,
            timestamp: new Date().toISOString(),
            agentId: agent.id,
            agentName: agent.name,
            tool: 'run_tests',
            target: testRes.command,
            status: testRes.ok ? 'ok' : 'error',
            summary: `${testRes.command} -> código ${testRes.returncode} (${testRes.duration_ms}ms)`,
          };
          logs.push(tLog);
          this.workspace.emitActivity({
            type: 'tests',
            agentId: agent.id,
            agentName: agent.name,
            status: testRes.ok ? 'ok' : 'error',
            message: tLog.summary,
          });
          sections.push(
            `EJECUCIÓN REAL DE PRUEBAS (${testRes.command}, exit=${testRes.returncode}):\n${compactTextForBudget(
              `${testRes.stdout}\n${testRes.stderr}`,
              2400
            )}`
          );
        } catch (err: unknown) {
          logs.push({
            id: `tool-${crypto.randomUUID().slice(0, 8)}`,
            timestamp: new Date().toISOString(),
            agentId: agent.id,
            agentName: agent.name,
            tool: 'run_tests',
            status: 'error',
            summary: err instanceof Error ? err.message : String(err),
          });
        }
      }

      if (hasPkg) {
        try {
          const buildRes = await tools.runControlledAction('build', true);
          if (!buildRes.ok) hasErrors = true;
          const bLog: AgentToolExecutionLog = {
            id: `tool-${crypto.randomUUID().slice(0, 8)}`,
            timestamp: new Date().toISOString(),
            agentId: agent.id,
            agentName: agent.name,
            tool: 'build_check',
            target: buildRes.command,
            status: buildRes.ok ? 'ok' : 'error',
            summary: `${buildRes.command} -> código ${buildRes.returncode} (${buildRes.duration_ms}ms)`,
          };
          logs.push(bLog);
          this.workspace.emitActivity({
            type: 'build',
            agentId: agent.id,
            agentName: agent.name,
            status: buildRes.ok ? 'ok' : 'error',
            message: bLog.summary,
          });
          sections.push(
            `VERIFICACIÓN DE BUILD (${buildRes.command}, exit=${buildRes.returncode}):\n${compactTextForBudget(
              `${buildRes.stdout}\n${buildRes.stderr}`,
              1800
            )}`
          );
        } catch {
          // ignore if no build script
        }
      }
    }

    return {
      contextReport: sections.join('\n\n'),
      logs,
      hasErrors,
    };
  }

  private async runDesignerToolchain(
    instruction: string,
    projectPath: string,
    agent: AgentProfile,
    freeModeOnly: boolean,
    allowPaid: boolean
  ): Promise<{ contextReport: string; logs: AgentToolExecutionLog[]; assetUrls: string[] }> {
    const logs: AgentToolExecutionLog[] = [];
    const assetUrls: string[] = [];
    const lower = instruction.toLowerCase();
    const wantsVisualAsset =
      agent.allowedTools.includes('image_gen') &&
      /(imagen|ilustración|ilustracion|logo|banner|mockup|concepto visual|hero|portada|icono|asset visual)/i.test(
        lower
      );

    if (wantsVisualAsset) {
      try {
        const imageProvider = freeModeOnly ? 'Pollinations' : 'Pollinations';
        const imageModel = 'flux';
        const { asset } = await generateMediaImage(
          {
            prompt: `Modern UI design visual asset, clean composition: ${instruction.slice(0, 320)}`,
            providerName: imageProvider,
            modelId: imageModel,
            aspectRatio: '16:9',
            width: 1024,
            height: 576,
            allowPaid,
            projectPath,
          },
          this.providers,
          this.studioStore
        );
        assetUrls.push(asset.fileUrl);
        const log: AgentToolExecutionLog = {
          id: `tool-${crypto.randomUUID().slice(0, 8)}`,
          timestamp: new Date().toISOString(),
          agentId: agent.id,
          agentName: agent.name,
          tool: 'image_gen',
          target: asset.filename,
          status: 'ok',
          summary: `Recurso visual generado: ${asset.fileUrl} (${asset.providerName}/${asset.modelId})`,
        };
        logs.push(log);
      } catch (err: unknown) {
        logs.push({
          id: `tool-${crypto.randomUUID().slice(0, 8)}`,
          timestamp: new Date().toISOString(),
          agentId: agent.id,
          agentName: agent.name,
          tool: 'image_gen',
          status: 'error',
          summary: `No se pudo generar recurso visual externo: ${err instanceof Error ? err.message : String(err)}`,
        });
      }
    }

    let uiFilesSummary = '';
    if (projectPath && fs.existsSync(projectPath)) {
      const uiFiles = this.workspace
        .listFiles('', projectPath, 200)
        .filter((f) => /\.(html|css|scss|tsx|jsx|svg)$/i.test(f.path))
        .slice(0, 8);
      if (uiFiles.length > 0) {
        logs.push({
          id: `tool-${crypto.randomUUID().slice(0, 8)}`,
          timestamp: new Date().toISOString(),
          agentId: agent.id,
          agentName: agent.name,
          tool: 'workspace_read',
          target: `${uiFiles.length} archivo(s) UI`,
          status: 'ok',
          summary: `Inspeccionados archivos visuales: ${uiFiles.map((f) => f.path).join(', ')}`,
        });
        uiFilesSummary = uiFiles
          .map((f) => {
            try {
              const content = this.workspace.readFile(f.path, projectPath);
              return `--- UI FILE ${f.path} ---\n${content.slice(0, 3000)}`;
            } catch {
              return '';
            }
          })
          .filter(Boolean)
          .join('\n\n');
      }
    }

    const parts: string[] = [];
    if (assetUrls.length > 0) {
      parts.push(`RECURSOS VISUALES GENERADOS POR HERRAMIENTA:\n${assetUrls.join('\n')}`);
    }
    if (uiFilesSummary) {
      parts.push(`ARCHIVOS DE INTERFAZ EN EL PROYECTO:\n${uiFilesSummary}`);
    }
    return { contextReport: parts.join('\n\n'), logs, assetUrls };
  }

  private applyWorkspaceActionsForAgent(
    agent: AgentProfile,
    outputText: string,
    projectPath: string,
    allowWorkspaceWrite: boolean,
    override?: ManualAgentOverride
  ): { touched: string[]; logs: AgentToolExecutionLog[] } {
    const touched: string[] = [];
    const logs: AgentToolExecutionLog[] = [];
    const canWrite =
      allowWorkspaceWrite &&
      Boolean(
        override?.canWriteFiles ??
          (agent.canWriteFiles ||
            agent.role === 'developer' ||
            agent.role === 'designer' ||
            agent.role === 'architect')
      );
    const actions = extractMinatoActions(outputText, canWrite);
    if (!actions) return { touched, logs };

    if (actions.memory && agent.allowedTools.includes('memory_rw')) {
      this.studioStore.addMemory({
        scope: projectPath ? 'project' : 'agent',
        scopeId: projectPath || agent.id,
        title: actions.memory.title,
        content: actions.memory.content,
        tags: actions.memory.tags || [agent.role, 'auto-memory'],
        sourceAgentId: agent.id,
        pinned: false,
      });
      logs.push({
        id: `tool-${crypto.randomUUID().slice(0, 8)}`,
        timestamp: new Date().toISOString(),
        agentId: agent.id,
        agentName: agent.name,
        tool: 'memory_rw',
        target: actions.memory.title,
        status: 'ok',
        summary: `Memoria guardada: ${actions.memory.title}`,
      });
    }

    if ((actions.folders.length > 0 || actions.files.length > 0) && !canWrite) {
      logs.push({
        id: `tool-${crypto.randomUUID().slice(0, 8)}`,
        timestamp: new Date().toISOString(),
        agentId: agent.id,
        agentName: agent.name,
        tool: 'workspace_write',
        status: 'blocked',
        summary:
          'Escritura directa deshabilitada para esta ejecución/agente; los cambios quedaron solo como propuesta.',
      });
      return { touched, logs };
    }

    if (!projectPath) return { touched, logs };

    for (const folder of actions.folders) {
      try {
        this.workspace.safePath(folder, projectPath, false);
        const full = path.resolve(projectPath, ...folder.split(/[\\/]+/).filter(Boolean));
        if (!fs.existsSync(full)) {
          this.workspace.createFolder(folder, true, projectPath, {
            agentId: agent.id,
            agentName: agent.name,
            summary: `Carpeta creada por ${agent.name}: ${folder}`,
          });
        }
      } catch (err: unknown) {
        logs.push({
          id: `tool-${crypto.randomUUID().slice(0, 8)}`,
          timestamp: new Date().toISOString(),
          agentId: agent.id,
          agentName: agent.name,
          tool: 'create_folder',
          target: folder,
          status: 'error',
          summary: err instanceof Error ? err.message : String(err),
        });
      }
    }

    for (const fileItem of actions.files) {
      try {
        const target = this.workspace.safePath(fileItem.path, projectPath, false);
        const exists = fs.existsSync(target) && fs.statSync(target).isFile();
        if (exists) {
          this.workspace.saveFile(fileItem.path, fileItem.content, true, projectPath, {
            agentId: agent.id,
            agentName: agent.name,
            summary: `${agent.name} actualizó ${fileItem.path}`,
          });
        } else {
          this.workspace.createFile(fileItem.path, fileItem.content, true, projectPath, {
            agentId: agent.id,
            agentName: agent.name,
            summary: `${agent.name} creó ${fileItem.path}`,
          });
        }
        touched.push(fileItem.path);
        logs.push({
          id: `tool-${crypto.randomUUID().slice(0, 8)}`,
          timestamp: new Date().toISOString(),
          agentId: agent.id,
          agentName: agent.name,
          tool: exists ? 'save_file' : 'create_file',
          target: fileItem.path,
          status: 'ok',
          summary: `${exists ? 'Actualizado' : 'Creado'} ${fileItem.path} con respaldo automático.`,
        });
      } catch (err: unknown) {
        logs.push({
          id: `tool-${crypto.randomUUID().slice(0, 8)}`,
          timestamp: new Date().toISOString(),
          agentId: agent.id,
          agentName: agent.name,
          tool: 'workspace_write',
          target: fileItem.path,
          status: 'error',
          summary: err instanceof Error ? err.message : String(err),
        });
      }
    }

    return { touched, logs };
  }

  private detectRoundContradictions(
    executions: GlobalAgentExecution[],
    auditorHasErrors: boolean
  ): string[] {
    const contradictions: string[] = [...detectStackContradictions(executions)];
    const failed = executions.filter((e) => e.status === 'error');
    if (failed.length > 0) {
      contradictions.push(
        `${failed.length} agente(s) no completaron su parte (${failed.map((f) => f.agentName).join(', ')}).`
      );
    }
    const auditorExec = executions.find((e) => e.role === 'auditor');
    const devExec = executions.find((e) => e.role === 'developer');
    if (auditorHasErrors && devExec && devExec.status === 'completed') {
      contradictions.push(
        'El Auditor detectó errores técnicos o fallos en pruebas/compilación tras los cambios del Programador; requiere corrección.'
      );
    }
    if (
      auditorExec &&
      auditorExec.status === 'completed' &&
      /(vulnerabilidad|error crítico|bloqueante|falla|rechaz|incompleto|no compila)/i.test(
        auditorExec.output
      )
    ) {
      contradictions.push(
        'El Auditor reportó hallazgos críticos o bloqueantes pendientes de resolución antes de dar el resultado por cerrado.'
      );
    }
    return Array.from(new Set(contradictions));
  }

  async *runStream(
    input: GlobalChatRunInput,
    externalSignal?: AbortSignal
  ): AsyncGenerator<GlobalChatEvent> {
    const settings = this.studioStore.getSettings();
    const freeModeOnly = settings.freeModeOnly;
    const allowPaid = Boolean(input.allowPaid);
    const coordinationMode: CoordinationMode = input.coordinationMode || 'auto';
    const allowWorkspaceWrite = Boolean(input.allowWorkspaceWrite);
    const sessionId = input.sessionId?.trim() || `gsess-${crypto.randomUUID().slice(0, 8)}`;
    const runId = `grun-${crypto.randomUUID().slice(0, 10)}`;
    const taskId = `task-${crypto.randomUUID().slice(0, 8)}`;

    const requestedAgents = input.agentIds
      .map((id) => this.studioStore.getAgent(id))
      .filter((a): a is AgentProfile => Boolean(a));

    if (requestedAgents.length === 0) {
      throw new Error('No se encontraron agentes válidos para la sesión.');
    }

    let projectPath = input.projectPath?.trim() || this.workspace.getActivePath() || '';
    if (projectPath) {
      try {
        this.workspace.authorizeProject(projectPath);
        projectPath = this.workspace.getActivePath() || projectPath;
      } catch {
        projectPath = this.workspace.getActivePath() || '';
      }
    }
    if (allowWorkspaceWrite && !projectPath) {
      projectPath = this.workspace.createSandboxProject('minato-live-app');
    }
    const uploadedRecords = this.uploadStore.getMany(input.attachmentIds || []);
    const { contextText: uploadsContext, images: inlineImages } =
      formatAttachmentsForPrompt(uploadedRecords);

    // Complexity triage in auto mode when full roster is selected
    const complexity = this.smartRouter.analyzeRequestComplexity(input.instruction, {
      hasWorkspace: Boolean(projectPath),
      allowWorkspaceWrite,
      hasAttachments: uploadedRecords.length > 0 || (input.documentIds?.length || 0) > 0,
    });

    let selectedAgents = requestedAgents;
    if (
      coordinationMode === 'auto' &&
      input.autoSelectAgents !== false &&
      complexity.level === 'simple' &&
      requestedAgents.length > 3
    ) {
      const subset = requestedAgents.filter((a) =>
        complexity.recommendedRoles.includes(a.role)
      );
      if (subset.length > 0) {
        selectedAgents = subset;
      }
    }

    const orchestratorTarget = this.resolveOrchestratorTarget(
      input.orchestratorProvider,
      input.orchestratorModel,
      freeModeOnly,
      allowPaid
    );

    const effectiveRounds =
      input.mode === 'parallel'
        ? 1
        : input.mode === 'review'
          ? Math.max(2, Math.min(input.maxRounds || 2, 3))
          : Math.max(1, Math.min(input.maxRounds || settings.defaultMaxRounds, 5));

    const masterAbort = new AbortController();
    if (externalSignal) {
      if (externalSignal.aborted) {
        masterAbort.abort();
      } else {
        externalSignal.addEventListener('abort', () => masterAbort.abort(), {
          once: true,
        });
      }
    }

    const workspaceContext = this.buildWorkspaceContext(input.instruction, projectPath);
    const docRecords = this.studioStore.getDocumentsByIds(input.documentIds || []);
    const docsContext =
      docRecords.length > 0
        ? docRecords
            .map(
              (d) =>
                `--- DOCUMENTO ${d.filename} (${d.formatName}) ---\n${d.extractedText.slice(0, 12_000)}`
            )
            .join('\n\n')
        : '';
    const sharedMemory = this.studioStore.buildScopedMemoryContext({
      scopes: input.memoryScopes || ['global', 'project'],
      projectPath,
      query: input.instruction,
    });

    const baseContextBlocks: string[] = [];
    if (sharedMemory) baseContextBlocks.push(`MEMORIA COMPARTIDA:\n${sharedMemory}`);
    if (workspaceContext) baseContextBlocks.push(`PROYECTO ACTIVO:\n${workspaceContext}`);
    if (uploadsContext) baseContextBlocks.push(`ARCHIVOS SUBIDOS:\n${uploadsContext}`);
    if (docsContext) baseContextBlocks.push(`DOCUMENTOS:\n${docsContext}`);
    const sharedContextText = compactTextForBudget(baseContextBlocks.join('\n\n'), 15_000);

    // Smart Model Router assignments
    const routingAssignments = this.smartRouter.assignModelsForRun({
      agents: selectedAgents,
      coordinationMode,
      instruction: input.instruction,
      estimatedContextChars: sharedContextText.length + input.instruction.length + 2500,
      hasImages: inlineImages.length > 0,
      freeModeOnly,
      allowPaid,
      fallbackProvider: orchestratorTarget.provider,
      manualOverrides: input.manualOverrides,
    });
    const assignmentByAgent = new Map(routingAssignments.map((r) => [r.agentId, r]));
    const overrideByAgent = new Map(
      (input.manualOverrides || []).map((o) => [o.agentId, o])
    );

    const run: GlobalChatRun = {
      id: runId,
      sessionId,
      instruction: input.instruction,
      mode: input.mode,
      coordinationMode,
      allowWorkspaceWrite,
      maxRounds: effectiveRounds,
      freeModeOnly,
      orchestratorProvider: orchestratorTarget.provider,
      orchestratorModel: orchestratorTarget.model,
      status: 'running',
      createdAt: new Date().toISOString(),
      rounds: [],
      finalSynthesis: '',
      liveNotes: [],
      attachmentIds: input.attachmentIds,
      memoryScopesUsed: input.memoryScopes || ['global', 'project'],
      routingAssignments,
      complexityLevel: complexity.level,
      recoveryLog: [],
      touchedFiles: [],
    };

    const ctrl: ActiveRunControl = {
      run,
      taskId,
      masterAbort,
      agentAborts: new Map(),
      userCancelledRun: false,
      userCancelledAgents: new Set<string>(),
      timedOutAgents: new Set<string>(),
      callCount: 0,
      maxCalls: Math.max(settings.maxCallsPerRun, selectedAgents.length * effectiveRounds + 6),
    };
    this.activeRuns.set(runId, ctrl);

    const taskRecord: TaskRecord = {
      id: taskId,
      type: 'global_chat',
      title: `Chat Global (${coordinationMode === 'manual' ? 'Manual' : 'Auto'} · ${selectedAgents.length} agentes): ${input.instruction.slice(0, 50)}`,
      status: 'running',
      progress: 5,
      agentIds: selectedAgents.map((a) => a.id),
      dependsOn: [],
      startedAt: run.createdAt,
      meta: {
        sessionId,
        runId,
        mode: input.mode,
        coordinationMode,
        rounds: effectiveRounds,
      },
    };
    this.studioStore.upsertTask(taskRecord);

    if (this.continuity && !input.allowDuplicate) {
      const dup = this.continuity.findDuplicateActiveTask(
        sessionId,
        input.instruction,
        projectPath
      );
      if (dup && dup.runId !== runId && this.supervisor) {
        const dupObs = this.supervisor.observeIncident({
          agentName: 'Orquestador Central',
          operation: 'duplicate_task_check',
          componentOrFile: 'GlobalOrchestrator',
          rawError: `Tarea duplicada detectada mientras checkpoint ${dup.id} (${dup.runId}) sigue activo.`,
          runId,
          taskId,
          sessionId,
          resolved: true,
        });
        yield {
          event: 'supervisor_event',
          runId,
          incident: dupObs.record,
          message: `Advertencia: ya existe una ejecución activa equivalente (${dup.runId}).`,
        };
      }
    }

    if (this.continuity) {
      const initialCp = this.continuity.saveCheckpoint({
        taskId,
        run,
        currentRound: 1,
        projectPath,
        status: 'active',
        completedAgentIds: [],
        failedAgentIds: [],
        cancelledByUser: false,
      });
      yield {
        event: 'checkpoint_saved',
        runId,
        checkpointId: initialCp.id,
        currentRound: 1,
        status: initialCp.status,
      };
    }

    yield { event: 'run_started', run, taskId };
    yield {
      event: 'routing_assignments',
      runId,
      assignments: routingAssignments,
      complexityLevel: complexity.level,
      rationale: complexity.rationale,
    };

    const runUsageList: TokenUsageBreakdown[] = [];

    try {
      // Step 1: Orchestrator task assignment & dependency wave plan
      const taskAssignments: Record<string, string> = {};
      const dependencyMap: Record<string, string[]> = {};
      let planSummary = `${complexity.rationale} Coordinando ${selectedAgents.length} agentes en modo ${input.mode.toUpperCase()} (${coordinationMode === 'manual' ? 'MODO MANUAL' : 'MODO AUTOMÁTICO'}).`;

      for (const a of selectedAgents) {
        const override = overrideByAgent.get(a.id);
        if (override?.assignedTask?.trim()) {
          taskAssignments[a.id] = override.assignedTask.trim();
        }
      }

      if (ctrl.callCount < ctrl.maxCalls && !masterAbort.signal.aborted) {
        ctrl.callCount += 1;
        try {
          const agentListDesc = selectedAgents
            .map((a) => {
              const override = overrideByAgent.get(a.id);
              const spec = override?.specialty?.trim() || a.specialty;
              return `- id: "${a.id}", nombre: "${a.name}", rol: "${a.role}", especialidad: "${spec}"`;
            })
            .join('\n');
          const planRes = await this.providers.ask(
            [
              {
                role: 'system',
                content:
                  'Eres MINATO ORQUESTADOR CENTRAL. Tu función es distribuir una instrucción global entre los agentes disponibles según su especialidad y dependencias reales. ' +
                  'Cuando haya Programador/Diseñador y Auditor y se cree/modifique código, haz que el Auditor dependa del Programador/Diseñador o revise en la siguiente ola para verificar los cambios reales. ' +
                  'Devuelve SOLO JSON válido con esta estructura: {"plan":"resumen de estrategia","tasks":{"agentId":"subtarea concreta y accionable"},"dependencies":{"agentId":["id_previo_opcional"]}}.',
              },
              {
                role: 'user',
                content: `INSTRUCCIÓN GLOBAL:\n${input.instruction}\n\nESCRITURA EN PROYECTO: ${allowWorkspaceWrite ? 'HABILITADA' : 'SOLO LECTURA'}\n\nAGENTES PARTICIPANTES:\n${agentListDesc}`,
              },
            ],
            orchestratorTarget.provider,
            masterAbort.signal,
            {
              modelOverride: orchestratorTarget.model,
              freeModeOnly,
              allowPaid,
              allowProviderFallback: true,
              telemetry: {
                runId,
                agentId: 'orchestrator',
                agentName: 'Orquestador Central',
                taskType: 'global_plan',
              },
            }
          );
          if (planRes.usage) runUsageList.push(planRes.usage);
          const parsedPlan = stripThinkAndExtractJson(planRes.response);
          if (parsedPlan) {
            if (typeof parsedPlan.plan === 'string' && parsedPlan.plan.trim()) {
              planSummary = parsedPlan.plan.trim();
            }
            if (parsedPlan.tasks && typeof parsedPlan.tasks === 'object') {
              for (const [aid, t] of Object.entries(
                parsedPlan.tasks as Record<string, unknown>
              )) {
                if (typeof t === 'string' && t.trim() && !taskAssignments[aid]) {
                  taskAssignments[aid] = t.trim();
                }
              }
            }
            if (
              parsedPlan.dependencies &&
              typeof parsedPlan.dependencies === 'object'
            ) {
              for (const [aid, deps] of Object.entries(
                parsedPlan.dependencies as Record<string, unknown>
              )) {
                if (Array.isArray(deps)) {
                  dependencyMap[aid] = deps.map(String).filter(Boolean);
                }
              }
            }
          }
        } catch {
          // Fallback cleanly to role-specialized assignments
        }
      }

      // Ensure DAG role ordering + Auditor waits for Developer/Designer when workspace writes are enabled
      const dagSteps = buildAgentExecutionDag(selectedAgents);
      const dagById = new Map(dagSteps.map((s) => [s.agentId, s]));
      const builderIds = selectedAgents
        .filter((a) => a.role === 'developer' || a.role === 'designer')
        .map((a) => a.id);
      for (const agent of selectedAgents) {
        const override = overrideByAgent.get(agent.id);
        const effSpec = override?.specialty?.trim() || agent.specialty;
        if (!taskAssignments[agent.id]) {
          taskAssignments[agent.id] = `Desde tu especialidad (${effSpec}), aborda: ${input.instruction}`;
        }
        if (
          allowWorkspaceWrite &&
          agent.role === 'auditor' &&
          builderIds.length > 0 &&
          (!dependencyMap[agent.id] || dependencyMap[agent.id].length === 0)
        ) {
          dependencyMap[agent.id] = builderIds.filter((id) => id !== agent.id);
        } else if (
          (!dependencyMap[agent.id] || dependencyMap[agent.id].length === 0) &&
          (dagById.get(agent.id)?.dependsOnAgentIds.length || 0) > 0 &&
          input.mode !== 'parallel'
        ) {
          dependencyMap[agent.id] = dagById.get(agent.id)!.dependsOnAgentIds;
        }
      }

      this.messageBus.publish({
        runId,
        round: 0,
        fromAgentId: 'orchestrator',
        fromAgentName: 'Orquestador Central',
        toAgentId: 'broadcast',
        type: 'plan',
        summary: compactTextForBudget(planSummary, 400),
        referencedFiles: [],
      });

      yield {
        event: 'orchestrator_plan',
        runId,
        plan: planSummary,
        tasks: taskAssignments,
      };

      // Step 2: Execute rounds with real parallel streaming + tools + recovery
      let previousRoundExecutions: GlobalAgentExecution[] = [];

      for (let roundNum = 1; roundNum <= effectiveRounds; roundNum++) {
        if (masterAbort.signal.aborted) break;
        yield { event: 'round_start', runId, roundNumber: roundNum };

        const executions = new Map<string, GlobalAgentExecution>();
        const queue: GlobalChatEvent[] = [];
        const queueWaiter: { resolve: (() => void) | null } = { resolve: null };
        const wakeQueue = () => {
          const fn = queueWaiter.resolve;
          if (fn) {
            queueWaiter.resolve = null;
            fn();
          }
        };
        const pushEvent = (ev: GlobalChatEvent) => {
          queue.push(ev);
          wakeQueue();
        };

        const completedPeers = previousRoundExecutions.filter(
          (e) => e.status === 'completed' && e.output.trim()
        );
        const perPeerBudget = Math.max(
          700,
          Math.floor(7500 / Math.max(1, completedPeers.length))
        );
        const peerSummary =
          completedPeers.length > 0
            ? completedPeers
                .map(
                  (e) =>
                    `### ${e.agentName} (${e.role} · ${e.providerName}/${e.modelId}):\n${compactTextForBudget(e.output, perPeerBudget)}`
                )
                .join('\n\n')
            : '';

        const liveNotesText =
          run.liveNotes.length > 0
            ? run.liveNotes
                .map((n) => `- [${n.role.toUpperCase()}]: ${n.content}`)
                .join('\n')
            : '';

        const wave1: AgentProfile[] = [];
        const wave2: AgentProfile[] = [];
        const selectedSet = new Set(selectedAgents.map((a) => a.id));

        for (const agent of selectedAgents) {
          const deps =
            roundNum === 1
              ? (dependencyMap[agent.id] || []).filter(
                  (d) => d !== agent.id && selectedSet.has(d)
                )
              : [];
          if (deps.length > 0) {
            wave2.push(agent);
          } else {
            wave1.push(agent);
          }
        }

        let roundAuditorErrors = false;

        const executeAgent = async (agent: AgentProfile) => {
          const assignment = assignmentByAgent.get(agent.id);
          const override = overrideByAgent.get(agent.id);
          const effSpecialty = override?.specialty?.trim() || agent.specialty;
          const assignedProvider = assignment?.providerName || orchestratorTarget.provider;
          const assignedModel = assignment?.modelId || orchestratorTarget.model;

          const assignedTask =
            roundNum === 1
              ? taskAssignments[agent.id]
              : input.mode === 'review'
                ? `Revisa críticamente las propuestas y cambios de tus compañeros (ronda ${roundNum - 1}), detecta errores/omisiones/contradicciones y entrega tu versión verificada.`
                : `Ronda de colaboración ${roundNum}: integra los aportes útiles del equipo, corrige fallos señalados por Auditor/Diseñador y refina la solución.`;

          const cfg = this.providers.get(assignedProvider);
          const available = this.providers.availableProviders();
          if (!cfg || !available.includes(assignedProvider)) {
            const failedExec: GlobalAgentExecution = {
              agentId: agent.id,
              agentName: agent.name,
              role: agent.role,
              specialty: effSpecialty,
              providerName: assignedProvider,
              modelId: assignedModel || '-',
              status: 'disconnected',
              task: assignedTask,
              round: roundNum,
              progress: 0,
              output: '',
              error: !cfg
                ? `Proveedor "${assignedProvider}" no configurado.`
                : `Proveedor "${assignedProvider}" sin API Key activa o deshabilitado.`,
              errorCategory: 'invalid_key',
              dependsOnAgentIds: dependencyMap[agent.id] || [],
              routingReason: assignment?.reason,
            };
            executions.set(agent.id, failedExec);
            if (this.supervisor) {
              const discObs = this.supervisor.observeIncident({
                agentName: agent.name,
                providerName: assignedProvider,
                modelId: assignedModel || '-',
                operation: `global_chat_round_${roundNum}`,
                componentOrFile: `agent:${agent.id}`,
                rawError: failedExec.error || 'Proveedor desconectado',
                runId,
                taskId,
                sessionId,
              });
              pushEvent({
                event: 'supervisor_event',
                runId,
                incident: discObs.record,
                message: `${agent.name}: ${discObs.diagnosis.probableCause}`,
              });
            }
            pushEvent({
              event: 'agent_status',
              runId,
              roundNumber: roundNum,
              agentId: agent.id,
              status: 'disconnected',
              progress: 0,
              providerName: failedExec.providerName,
              modelId: failedExec.modelId,
              task: assignedTask,
              error: failedExec.error,
              routingReason: assignment?.reason,
            });
            pushEvent({
              event: 'agent_done',
              runId,
              roundNumber: roundNum,
              execution: failedExec,
            });
            return;
          }

          if (ctrl.callCount >= ctrl.maxCalls) {
            const limitExec: GlobalAgentExecution = {
              agentId: agent.id,
              agentName: agent.name,
              role: agent.role,
              specialty: effSpecialty,
              providerName: assignedProvider,
              modelId: assignedModel,
              status: 'cancelled',
              task: assignedTask,
              round: roundNum,
              progress: 0,
              output: '',
              error: `Límite máximo de llamadas por ejecución (${ctrl.maxCalls}) alcanzado.`,
            };
            executions.set(agent.id, limitExec);
            pushEvent({
              event: 'agent_done',
              runId,
              roundNumber: roundNum,
              execution: limitExec,
            });
            return;
          }
          ctrl.callCount += 1;

          const agentAbort = new AbortController();
          ctrl.agentAborts.set(agent.id, agentAbort);
          const onMasterAbort = () => agentAbort.abort();
          masterAbort.signal.addEventListener('abort', onMasterAbort, { once: true });
          const attemptTimeoutMs = settings.defaultAgentTimeoutSec * 1000;
          let activeTimeoutTimer: ReturnType<typeof setTimeout> | undefined;

          const startedAt = new Date().toISOString();
          const startedMs = Date.now();
          const execObj: GlobalAgentExecution = {
            agentId: agent.id,
            agentName: agent.name,
            role: agent.role,
            specialty: effSpecialty,
            providerName: assignedProvider,
            modelId: assignedModel,
            status: 'connecting',
            task: assignedTask,
            round: roundNum,
            progress: 10,
            startedAt,
            output: '',
            dependsOnAgentIds: dependencyMap[agent.id] || [],
            routingReason: assignment?.reason,
            diversityApplied: assignment?.diversityApplied,
            toolLogs: [],
            recoveryEvents: [],
            touchedFiles: [],
            generatedAssetUrls: [],
          };
          executions.set(agent.id, execObj);
          pushEvent({
            event: 'agent_status',
            runId,
            roundNumber: roundNum,
            agentId: agent.id,
            status: 'connecting',
            progress: 10,
            providerName: assignedProvider,
            modelId: assignedModel,
            task: assignedTask,
            routingReason: assignment?.reason,
            diversityApplied: assignment?.diversityApplied,
          });

          try {
            // Execute real specialized toolchains before LLM reasoning
            let toolContext = '';
            if (agent.role === 'auditor') {
              const auditRes = await this.runAuditorToolchain(
                projectPath,
                agent,
                allowWorkspaceWrite || roundNum > 1 || Boolean(projectPath)
              );
              if (auditRes.hasErrors) roundAuditorErrors = true;
              for (const log of auditRes.logs) {
                execObj.toolLogs!.push(log);
                pushEvent({
                  event: 'agent_tool',
                  runId,
                  roundNumber: roundNum,
                  agentId: agent.id,
                  log,
                });
              }
              toolContext = auditRes.contextReport;
            } else if (agent.role === 'designer') {
              const designRes = await this.runDesignerToolchain(
                input.instruction,
                projectPath,
                agent,
                freeModeOnly,
                allowPaid
              );
              for (const log of designRes.logs) {
                execObj.toolLogs!.push(log);
                pushEvent({
                  event: 'agent_tool',
                  runId,
                  roundNumber: roundNum,
                  agentId: agent.id,
                  log,
                });
              }
              if (designRes.assetUrls.length > 0) {
                execObj.generatedAssetUrls = designRes.assetUrls;
              }
              toolContext = designRes.contextReport;
            }

            const agentMemory = this.studioStore.buildScopedMemoryContext({
              scopes: ['agent'],
              agentId: agent.id,
              maxChars: 2000,
            });

            const rawWaveDeps = (dependencyMap[agent.id] || [])
              .map((depId) => executions.get(depId))
              .filter((d): d is GlobalAgentExecution => Boolean(d && d.output.trim()));
            const perDepBudget = Math.max(
              700,
              Math.floor(5500 / Math.max(1, rawWaveDeps.length))
            );
            const waveDeps = rawWaveDeps
              .map(
                (d) =>
                  `--- RESULTADO DE DEPENDENCIA (${d.agentName}) ---\n${compactTextForBudget(d.output, perDepBudget)}`
              )
              .join('\n\n');

            const canAgentWrite =
              allowWorkspaceWrite &&
              Boolean(
                override?.canWriteFiles ??
                  (agent.canWriteFiles ||
                    agent.role === 'developer' ||
                    agent.role === 'designer' ||
                    agent.role === 'architect')
              );

            const writeProtocol = canAgentWrite
              ? `\n\nPROTOCOLO DE ESCRITURA EN PROYECTO Y LIVE STUDIO (OBLIGATORIO CUANDO CREES O MODIFIQUES CÓDIGO):
Para que tus archivos aparezcan automáticamente en el explorador, editor y vista previa de Live Studio (proyecto "${path.basename(projectPath) || 'workspace'}"), incluye AL FINAL de tu respuesta un bloque JSON exacto:
\`\`\`minato-actions
{
  "folders": ["cafe-aurora"],
  "files": [
    { "path": "cafe-aurora/index.html", "action": "create", "content": "<!DOCTYPE html>..." }
  ]
}
\`\`\`
REGLAS: Usa rutas relativas válidas (sin '..'), entrega el código completo y funcional sin TODOs ni placeholders. Si generas HTML/CSS/JS, escribe TODOS los archivos necesarios en ese bloque.`
              : `\n\nMODO SOLO LECTURA ACTIVO:
NO tienes permiso para escribir archivos en disco en esta ejecución.
REGLA DE HONESTIDAD: NUNCA afirmes que "los archivos fueron creados" o "guardados en el proyecto". Presenta el código completo como propuesta dentro de bloques markdown claramente etiquetados con el nombre de cada archivo (ejemplo: ### \`index.html\` seguido de \`\`\`html) para que el usuario pueda revisarlo o aplicarlo a Live Studio con un clic.`;

            const roleStrictRules =
              agent.role === 'auditor'
                ? '\nREGLA CRÍTICA DE AUDITORÍA: Basa tus hallazgos EXCLUSIVAMENTE en archivos reales del proyecto y en las salidas reales de diagnóstico/pruebas/build ejecutadas arriba. Nunca apruebes a ciegas ni afirmes que un test pasó si no hay evidencia en la salida real.'
                : agent.role === 'designer'
                  ? '\nREGLA DE DISEÑO UI/UX: Define sistema visual coherente (paleta, tipografía, espaciado, jerarquía, estados vacío/error/carga, responsive) y revisa la coherencia visual real de los archivos del proyecto.'
                  : '';

            const busContext = this.messageBus.buildContextForAgent(runId, agent.id, 8);

            const buildUserPrompt = (compactMode: boolean) => {
              const parts = [
                `INSTRUCCIÓN GLOBAL DEL USUARIO:\n${compactMode ? compactTextForBudget(input.instruction, 1500) : input.instruction}`,
                `TU SUBTAREA ASIGNADA (Ronda ${roundNum}):\n${assignedTask}`,
              ];
              if (busContext) {
                parts.push(
                  `BUS INTER-AGENTE (mensajes recientes):\n${compactMode ? compactTextForBudget(busContext, 1200) : busContext}`
                );
              }
              if (toolContext) {
                parts.push(
                  compactMode ? compactTextForBudget(toolContext, 2400) : toolContext
                );
              }
              if (sharedContextText) {
                parts.push(
                  compactMode
                    ? compactTextForBudget(sharedContextText, 3000)
                    : sharedContextText
                );
              }
              if (waveDeps) {
                parts.push(compactMode ? compactTextForBudget(waveDeps, 1800) : waveDeps);
              }
              if (peerSummary) {
                parts.push(
                  `RESULTADOS DE OTROS AGENTES DE LA RONDA ANTERIOR:\n${
                    compactMode ? compactTextForBudget(peerSummary, 2200) : peerSummary
                  }`
                );
              }
              if (liveNotesText) {
                parts.push(`INTERVENCIONES EN VIVO DEL USUARIO:\n${liveNotesText}`);
              }
              return parts.join('\n\n');
            };

            const sysPrompt = [
              `Eres el agente "${agent.name}" (rol: ${agent.role}) en MINATO AI STUDIO 3.0.`,
              `Especialidad: ${effSpecialty}.`,
              agent.systemInstructions,
              roleStrictRules,
              writeProtocol,
              agentMemory ? `Tu memoria persistente:\n${agentMemory}` : '',
              'Responde en español con claridad técnica, estructura directa y sin relleno innecesario.',
            ]
              .filter(Boolean)
              .join('\n\n');

            execObj.status = 'working';
            execObj.progress = 25;
            pushEvent({
              event: 'agent_status',
              runId,
              roundNumber: roundNum,
              agentId: agent.id,
              status: 'working',
              progress: 25,
              providerName: assignedProvider,
              modelId: assignedModel,
            });

            const allowFallback =
              coordinationMode === 'manual' ? Boolean(override?.allowFallback) : true;
            const chunks: string[] = [];

            const runAgentAttempt = async (
              compactMode: boolean,
              forceFallback = false
            ) => {
              const userContent = buildUserPrompt(compactMode);
              const useVisionImages =
                inlineImages.length > 0 &&
                (assignment?.matchedCapabilities.includes('vision') ||
                  agent.role === 'designer' ||
                  agent.role === 'researcher');

              const attemptAbort = new AbortController();
              const onParentAbort = () => attemptAbort.abort();
              if (agentAbort.signal.aborted) {
                attemptAbort.abort();
              } else {
                agentAbort.signal.addEventListener('abort', onParentAbort, { once: true });
              }
              if (activeTimeoutTimer) clearTimeout(activeTimeoutTimer);
              activeTimeoutTimer = setTimeout(() => {
                ctrl.timedOutAgents.add(agent.id);
                attemptAbort.abort();
              }, attemptTimeoutMs);

              try {
                for await (const ev of this.providers.askStream(
                  [
                    { role: 'system', content: sysPrompt },
                    {
                      role: 'user',
                      content: userContent,
                      ...(useVisionImages ? { images: inlineImages.slice(0, 3) } : {}),
                    },
                  ],
                  assignedProvider,
                  attemptAbort.signal,
                  {
                    modelOverride: assignedModel,
                    freeModeOnly,
                    allowPaid,
                    allowProviderFallback: allowFallback || forceFallback,
                    candidateOrder: assignment?.fallbackCandidates,
                    telemetry: {
                      runId,
                      agentId: agent.id,
                      agentName: agent.name,
                      taskType: `global_${agent.role}`,
                      role: agent.role,
                    },
                  }
                )) {
                  if (ev.event === 'start') {
                    execObj.providerName = ev.provider || execObj.providerName;
                    execObj.modelId = ev.model || execObj.modelId;
                  } else if (ev.event === 'provider_fallback') {
                    const rec: RecoveryEvent = {
                      id: `rec-${crypto.randomUUID().slice(0, 8)}`,
                      timestamp: new Date().toISOString(),
                      agentId: agent.id,
                      agentName: agent.name,
                      fromProvider: ev.fromProvider,
                      fromModel: ev.fromModel,
                      toProvider: ev.toProvider,
                      toModel: ev.toModel,
                      errorCategory: ev.errorCategory,
                      reason: ev.reason,
                      attempt: ev.attempt,
                    };
                    execObj.recoveryEvents!.push(rec);
                    run.recoveryLog!.push(rec);
                    pushEvent({
                      event: 'recovery_event',
                      runId,
                      roundNumber: roundNum,
                      agentId: agent.id,
                      recovery: rec,
                    });
                  } else if (ev.event === 'chunk' && ev.delta) {
                    chunks.push(ev.delta);
                    execObj.output += ev.delta;
                    execObj.providerName = ev.provider || execObj.providerName;
                    execObj.modelId = ev.model || assignedModel;
                    execObj.progress = Math.min(92, 25 + Math.floor(chunks.length / 2));
                    pushEvent({
                      event: 'agent_delta',
                      runId,
                      roundNumber: roundNum,
                      agentId: agent.id,
                      delta: ev.delta,
                    });
                  } else if (ev.event === 'done') {
                    execObj.output = ev.response || execObj.output;
                    execObj.providerName = ev.provider || execObj.providerName;
                    execObj.modelId = ev.model || execObj.modelId;
                    if (ev.usage) {
                      execObj.usage = ev.usage;
                      runUsageList.push(ev.usage);
                    }
                  }
                }
              } finally {
                if (activeTimeoutTimer) clearTimeout(activeTimeoutTimer);
                agentAbort.signal.removeEventListener('abort', onParentAbort);
              }
            };

            try {
              await runAgentAttempt(false, false);
            } catch (firstErr: unknown) {
              const firstMsg =
                firstErr instanceof Error ? firstErr.message : String(firstErr);
              const firstCategory = classifyAiError(firstMsg);
              const userStopped =
                ctrl.userCancelledRun ||
                ctrl.userCancelledAgents.has(agent.id) ||
                agentAbort.signal.aborted;
              const wasTimeout = ctrl.timedOutAgents.has(agent.id) || firstCategory === 'timeout';
              const shouldRetryCompactOrSwitch =
                !userStopped &&
                chunks.length === 0 &&
                (isPayloadOrRateLimitError(firstMsg) ||
                  firstCategory === 'context_too_large' ||
                  wasTimeout ||
                  firstCategory === 'empty_or_malformed') &&
                (allowFallback || firstCategory === 'context_too_large' || isPayloadOrRateLimitError(firstMsg));

              if (shouldRetryCompactOrSwitch) {
                execObj.status = 'repairing';
                execObj.progress = 42;
                pushEvent({
                  event: 'agent_status',
                  runId,
                  roundNumber: roundNum,
                  agentId: agent.id,
                  status: 'repairing',
                  progress: 42,
                  providerName: execObj.providerName,
                  modelId: execObj.modelId,
                  error: `Reintentando automáticamente (${wasTimeout ? 'timeout' : firstCategory})...`,
                });
                if (this.supervisor) {
                  const retryObs = this.supervisor.observeIncident({
                    agentName: agent.name,
                    providerName: execObj.providerName,
                    modelId: execObj.modelId,
                    operation: `global_chat_round_${roundNum}_attempt_1`,
                    componentOrFile: `agent:${agent.id}`,
                    rawError: firstMsg,
                    timeoutTriggered: wasTimeout,
                    runId,
                    taskId,
                    sessionId,
                    retryCount: 1,
                    resolved: false,
                  });
                  pushEvent({
                    event: 'supervisor_event',
                    runId,
                    incident: retryObs.record,
                    message: `${agent.name}: recuperando ante ${retryObs.diagnosis.errorType} (compactación/espera progresiva).`,
                  });
                }
                const delayMs = process.env.NODE_ENV === 'test' ? 20 : 650;
                await new Promise((r) => setTimeout(r, delayMs));
                ctrl.timedOutAgents.delete(agent.id);
                await runAgentAttempt(true, allowFallback);
              } else {
                throw firstErr;
              }
            }

            // Apply authorized workspace file/memory actions if emitted
            const applied = this.applyWorkspaceActionsForAgent(
              agent,
              execObj.output,
              projectPath,
              allowWorkspaceWrite,
              override
            );
            for (const log of applied.logs) {
              execObj.toolLogs!.push(log);
              pushEvent({
                event: 'agent_tool',
                runId,
                roundNumber: roundNum,
                agentId: agent.id,
                log,
              });
            }
            if (applied.touched.length > 0) {
              execObj.touchedFiles!.push(...applied.touched);
              for (const f of applied.touched) {
                if (!run.touchedFiles!.includes(f)) run.touchedFiles!.push(f);
              }
            }

            execObj.status = 'completed';
            execObj.progress = 100;
            execObj.finishedAt = new Date().toISOString();
            execObj.durationMs = Date.now() - startedMs;
            this.messageBus.publish({
              runId,
              round: roundNum,
              fromAgentId: agent.id,
              fromAgentName: agent.name,
              toAgentId: 'broadcast',
              type: agent.role === 'auditor' ? 'critique' : 'proposal',
              summary: compactTextForBudget(execObj.output, 350),
              referencedFiles: [...(execObj.touchedFiles || [])],
            });
            if (this.supervisor && (execObj.recoveryEvents?.length || 0) > 0) {
              this.supervisor.logInfo({
                agentName: agent.name,
                providerName: execObj.providerName,
                modelId: execObj.modelId,
                operation: `global_chat_round_${roundNum}_recovered`,
                componentOrFile: `agent:${agent.id}`,
                message: `${agent.name} completó tras recuperación automática (${execObj.recoveryEvents!.length} salto(s)).`,
                durationMs: execObj.durationMs,
                runId,
                taskId,
                sessionId,
              });
            }
            pushEvent({
              event: 'agent_status',
              runId,
              roundNumber: roundNum,
              agentId: agent.id,
              status: 'completed',
              progress: 100,
              providerName: execObj.providerName,
              modelId: execObj.modelId,
            });
            pushEvent({
              event: 'agent_done',
              runId,
              roundNumber: roundNum,
              execution: { ...execObj },
            });
          } catch (err: unknown) {
            const isUserCancelled =
              ctrl.userCancelledRun || ctrl.userCancelledAgents.has(agent.id);
            const isTimedOut = ctrl.timedOutAgents.has(agent.id);
            const isInternalAbort =
              !isUserCancelled &&
              !isTimedOut &&
              (agentAbort.signal.aborted || masterAbort.signal.aborted);
            const errMsg = err instanceof Error ? err.message : String(err);
            const category: AiErrorCategory = isUserCancelled
              ? 'user_cancelled'
              : isTimedOut
                ? 'timeout'
                : isInternalAbort
                  ? 'internal_abort'
                  : classifyAiError(errMsg);
            execObj.status = isUserCancelled || isInternalAbort ? 'cancelled' : 'error';
            execObj.progress = 100;
            execObj.finishedAt = new Date().toISOString();
            execObj.durationMs = Date.now() - startedMs;
            execObj.errorCategory = category;
            execObj.error = isUserCancelled
              ? 'Cancelado manualmente por el usuario.'
              : isTimedOut
                ? `Tiempo de espera agotado (${settings.defaultAgentTimeoutSec}s) sin respuesta completa del proveedor.`
                : isInternalAbort
                  ? 'Canal interrumpido internamente antes de completar.'
                  : coordinationMode === 'manual' && !override?.allowFallback
                    ? `[Modo Manual · ${category}] ${errMsg}`
                    : errMsg;

            if (this.supervisor) {
              const obs = this.supervisor.observeIncident({
                agentName: agent.name,
                providerName: execObj.providerName,
                modelId: execObj.modelId,
                operation: `global_chat_round_${roundNum}`,
                componentOrFile: `agent:${agent.id}`,
                rawError: execObj.error,
                durationMs: execObj.durationMs,
                runId,
                taskId,
                sessionId,
                cancelledByUser: isUserCancelled,
                timeoutTriggered: isTimedOut,
                internalAbort: isInternalAbort,
              });
              pushEvent({
                event: 'supervisor_event',
                runId,
                incident: obs.record,
                message: `${agent.name}: ${obs.diagnosis.probableCause}`,
              });
            }

            pushEvent({
              event: 'agent_status',
              runId,
              roundNumber: roundNum,
              agentId: agent.id,
              status: execObj.status,
              progress: 100,
              providerName: execObj.providerName,
              modelId: execObj.modelId,
              error: execObj.error,
            });
            pushEvent({
              event: 'agent_done',
              runId,
              roundNumber: roundNum,
              execution: { ...execObj },
            });
          } finally {
            if (activeTimeoutTimer) clearTimeout(activeTimeoutTimer);
            masterAbort.signal.removeEventListener('abort', onMasterAbort);
            ctrl.agentAborts.delete(agent.id);
          }
        };

        for (const w2 of wave2) {
          const assignment = assignmentByAgent.get(w2.id);
          yield {
            event: 'agent_status',
            runId,
            roundNumber: roundNum,
            agentId: w2.id,
            status: 'waiting',
            progress: 5,
            providerName: assignment?.providerName || orchestratorTarget.provider,
            modelId: assignment?.modelId || '-',
            task: taskAssignments[w2.id],
            routingReason: assignment?.reason,
          };
        }

        let finished = false;
        const runnerPromise = (async () => {
          try {
            await runWithConcurrency(
              wave1,
              settings.defaultMaxConcurrentAgents,
              executeAgent
            );
            if (wave2.length > 0 && !masterAbort.signal.aborted) {
              await runWithConcurrency(
                wave2,
                settings.defaultMaxConcurrentAgents,
                executeAgent
              );
            }
          } finally {
            finished = true;
            wakeQueue();
          }
        })();

        while (!finished || queue.length > 0) {
          if (queue.length > 0) {
            yield queue.shift()!;
          } else if (!finished) {
            await new Promise<void>((resolve) => {
              queueWaiter.resolve = resolve;
            });
          }
        }
        await runnerPromise;

        const roundExecutions = selectedAgents
          .map((a) => executions.get(a.id))
          .filter((e): e is GlobalAgentExecution => Boolean(e));

        previousRoundExecutions = roundExecutions;
        const contradictions = this.detectRoundContradictions(
          roundExecutions,
          roundAuditorErrors
        );
        if (contradictions.length > 0) {
          yield {
            event: 'contradictions',
            runId,
            roundNumber: roundNum,
            items: contradictions,
          };
        }

        const roundRecord: GlobalChatRound = {
          roundNumber: roundNum,
          orchestratorPlan: roundNum === 1 ? planSummary : `Ronda de colaboración #${roundNum}`,
          executions: roundExecutions,
          contradictions,
          synthesis: '',
        };
        run.rounds.push(roundRecord);

        const taskProg = Math.min(85, 20 + Math.round((roundNum / effectiveRounds) * 60));
        this.studioStore.upsertTask({
          ...taskRecord,
          progress: taskProg,
        });

        if (this.continuity) {
          const completedIds = roundExecutions
            .filter((e) => e.status === 'completed')
            .map((e) => e.agentId);
          const failedIds = roundExecutions
            .filter((e) => e.status !== 'completed')
            .map((e) => e.agentId);
          const cp = this.continuity.saveCheckpoint({
            taskId,
            run,
            currentRound: roundNum,
            projectPath,
            status: ctrl.userCancelledRun ? 'user_cancelled' : 'active',
            completedAgentIds: completedIds,
            failedAgentIds: failedIds,
            cancelledByUser: ctrl.userCancelledRun,
          });
          yield {
            event: 'checkpoint_saved',
            runId,
            checkpointId: cp.id,
            currentRound: roundNum,
            status: cp.status,
          };
        }
      }

      // Step 3: Final Orchestrator Synthesis
      const completedOutputs = previousRoundExecutions.filter(
        (e) => e.status === 'completed' && e.output.trim()
      );
      if (!masterAbort.signal.aborted && completedOutputs.length > 0) {
        const buildSynthesisPrompt = (totalReportBudgetChars: number, instructionLimit: number) => {
          const perAgentBudget = Math.max(
            420,
            Math.floor(totalReportBudgetChars / Math.max(1, completedOutputs.length))
          );
          const blocks = previousRoundExecutions.map((e) => {
            if (e.status !== 'completed') {
              return `### ${e.agentName} (${e.role}) — ESTADO: ${e.status.toUpperCase()}\nError/Motivo: ${compactTextForBudget(e.error || 'Sin respuesta', 220)}`;
            }
            const toolSummary =
              e.toolLogs && e.toolLogs.length > 0
                ? `\n[Herramientas ejecutadas: ${e.toolLogs.map((t) => `${t.tool}=${t.status}`).join(', ')}]`
                : '';
            return `### ${e.agentName} (${e.role} · ${e.providerName}/${e.modelId})${toolSummary}\n${compactTextForBudget(e.output, perAgentBudget)}`;
          });
          const liveNotesSummary =
            run.liveNotes.length > 0
              ? `\n\nNOTAS EN VIVO DEL USUARIO:\n${compactTextForBudget(
                  run.liveNotes.map((n) => `- ${n.content}`).join('\n'),
                  900
                )}`
              : '';
          const touchedSummary =
            run.touchedFiles && run.touchedFiles.length > 0
              ? `\n\nARCHIVOS MODIFICADOS/CREADOS EN WORKSPACE:\n${run.touchedFiles.join(', ')}`
              : '';
          return `INSTRUCCIÓN ORIGINAL:\n${compactTextForBudget(input.instruction, instructionLimit)}${liveNotesSummary}${touchedSummary}\n\nRESULTADOS POR AGENTE:\n${blocks.join('\n\n')}`;
        };

        const synthesisSystemPrompt =
          'Eres MINATO ORQUESTADOR CENTRAL en MINATO AI STUDIO 3.0. ' +
          'Sintetiza los resultados reales producidos por todos los agentes participantes. ' +
          'Incluye obligatoriamente: 1) Síntesis ejecutiva unificada y solución final accionable; 2) Contradicciones, errores detectados por Auditor/herramientas o riesgos pendientes; 3) Transparencia total sobre qué agentes completaron, qué falló (si hubo fallos o recuperaciones) y qué archivos reales se crearon o modificaron. ' +
          (allowWorkspaceWrite
            ? 'Si ARCHIVOS MODIFICADOS/CREADOS EN WORKSPACE está vacío y hay código completo, incluye los bloques de código completos o un bloque ```minato-actions al final.'
            : 'IMPORTANTE: La escritura directa en workspace estuvo DESACTIVADA (solo lectura). NUNCA afirmes que los archivos fueron creados o escritos en el proyecto; indica claramente que el código quedó como propuesta lista para aplicar a Live Studio.');

        const synthesisPasses = [
          { reportBudget: 12_000, instructionLimit: 1_800 },
          { reportBudget: 5_200, instructionLimit: 900 },
        ];

        let lastSynthError = '';
        let synthesisSucceeded = false;

        for (let passIdx = 0; passIdx < synthesisPasses.length; passIdx++) {
          if (masterAbort.signal.aborted) break;
          const pass = synthesisPasses[passIdx];
          run.finalSynthesis = '';
          yield {
            event: 'synthesis_start',
            runId,
            provider: orchestratorTarget.provider,
            model: orchestratorTarget.model,
          };

          let streamedChunks = 0;
          try {
            for await (const ev of this.providers.askStream(
              [
                { role: 'system', content: synthesisSystemPrompt },
                {
                  role: 'user',
                  content: buildSynthesisPrompt(pass.reportBudget, pass.instructionLimit),
                },
              ],
              orchestratorTarget.provider,
              masterAbort.signal,
              {
                modelOverride: orchestratorTarget.model,
                freeModeOnly,
                allowPaid,
                allowProviderFallback: true,
                telemetry: {
                  runId,
                  agentId: 'orchestrator',
                  agentName: 'Orquestador Central',
                  taskType: 'global_synthesis',
                },
              }
            )) {
              if (ev.event === 'start') {
                run.orchestratorProvider = ev.provider || run.orchestratorProvider;
                run.orchestratorModel = ev.model || run.orchestratorModel;
              } else if (ev.event === 'chunk' && ev.delta) {
                streamedChunks += 1;
                run.finalSynthesis += ev.delta;
                run.orchestratorProvider = ev.provider || run.orchestratorProvider;
                run.orchestratorModel = ev.model || run.orchestratorModel;
                yield { event: 'synthesis_delta', runId, delta: ev.delta };
              } else if (ev.event === 'done') {
                if (ev.response) run.finalSynthesis = ev.response;
                run.orchestratorProvider = ev.provider || run.orchestratorProvider;
                run.orchestratorModel = ev.model || run.orchestratorModel;
                if (ev.usage) runUsageList.push(ev.usage);
              }
            }
            if (run.finalSynthesis.trim()) {
              synthesisSucceeded = true;
              if (run.rounds.length > 0) {
                run.rounds[run.rounds.length - 1].synthesis = run.finalSynthesis;
              }
              break;
            }
          } catch (synthErr: unknown) {
            lastSynthError =
              synthErr instanceof Error ? synthErr.message : String(synthErr);
            if (
              streamedChunks > 0 ||
              masterAbort.signal.aborted ||
              !isPayloadOrRateLimitError(lastSynthError)
            ) {
              break;
            }
          }
        }

        if (!synthesisSucceeded && !run.finalSynthesis.trim()) {
          run.finalSynthesis = `No se pudo generar la síntesis central automática (${lastSynthError || 'sin respuesta del sintetizador'}). Revisa las respuestas individuales de cada agente.`;
        }
      } else if (masterAbort.signal.aborted) {
        run.finalSynthesis = 'Ejecución cancelada por el usuario.';
      } else {
        run.finalSynthesis =
          'Ningún agente pudo completar la tarea en esta ejecución. Revisa el estado de conexión/API Key, las cuotas o el Modo Gratis en cada tarjeta.';
      }

      if (
        allowWorkspaceWrite &&
        !masterAbort.signal.aborted &&
        (run.touchedFiles?.length || 0) === 0 &&
        projectPath &&
        run.finalSynthesis.trim()
      ) {
        const synthActions = extractMinatoActions(run.finalSynthesis, true);
        if (synthActions && (synthActions.files.length > 0 || synthActions.folders.length > 0)) {
          const appliedSynth = this.applyWorkspaceActionsForAgent(
            {
              id: 'agent-developer',
              name: 'Orquestador Central',
              role: 'developer',
              specialty: 'Síntesis e implementación',
              providerName: run.orchestratorProvider,
              modelId: run.orchestratorModel,
              systemInstructions: '',
              allowedTools: ['workspace_read', 'diff_propose'],
              canWriteFiles: true,
              color: '#38bdf8',
              enabled: true,
              createdAt: run.createdAt,
              updatedAt: run.createdAt,
            },
            run.finalSynthesis,
            projectPath,
            true,
            { agentId: 'orchestrator', canWriteFiles: true }
          );
          if (appliedSynth.touched.length > 0) {
            for (const f of appliedSynth.touched) {
              if (!run.touchedFiles!.includes(f)) run.touchedFiles!.push(f);
            }
          }
        }
      }

      if (runUsageList.length > 0) {
        run.usageTotals = UsageTracker.mergeBreakdowns(runUsageList);
        yield { event: 'usage_update', runId, usageTotals: run.usageTotals };
      }

      const anyFailed = previousRoundExecutions.some((e) => e.status === 'error');
      run.status = masterAbort.signal.aborted
        ? 'cancelled'
        : completedOutputs.length > 0
          ? 'completed'
          : 'error';
      run.finishedAt = new Date().toISOString();

      this.studioStore.saveGlobalSessionRun(sessionId, run);
      this.studioStore.upsertTask({
        ...taskRecord,
        status:
          run.status === 'cancelled'
            ? 'cancelled'
            : run.status === 'error'
              ? 'failed'
              : 'completed',
        progress: 100,
        finishedAt: run.finishedAt,
        durationMs: Date.now() - Date.parse(run.createdAt),
        resultSummary: `${anyFailed ? '[Parcial] ' : ''}${run.finalSynthesis.slice(0, 220)}`,
      });

      if (run.status === 'completed' && run.finalSynthesis.trim()) {
        this.studioStore.addMemory({
          scope: 'task_history',
          scopeId: projectPath || 'global',
          title: `Chat Global (${coordinationMode}): ${input.instruction.slice(0, 65)}`,
          content: run.finalSynthesis.slice(0, 1200),
          tags: ['chat-global', input.mode, coordinationMode],
          pinned: false,
        });
      }

      if (this.continuity) {
        const lastRoundExecs = run.rounds[run.rounds.length - 1]?.executions || [];
        const completedIds = lastRoundExecs
          .filter((e) => e.status === 'completed')
          .map((e) => e.agentId);
        const failedIds = lastRoundExecs
          .filter((e) => e.status !== 'completed')
          .map((e) => e.agentId);
        const cpStatus: TaskCheckpointRecord['status'] = ctrl.userCancelledRun
          ? 'user_cancelled'
          : run.status === 'cancelled'
            ? 'interrupted'
            : run.status === 'error'
              ? 'failed'
              : 'completed';
        const finalCp = this.continuity.saveCheckpoint({
          taskId,
          run,
          currentRound: Math.max(1, run.rounds.length),
          projectPath,
          status: cpStatus,
          completedAgentIds: completedIds,
          failedAgentIds: failedIds,
          cancelledByUser: ctrl.userCancelledRun,
        });
        yield {
          event: 'checkpoint_saved',
          runId,
          checkpointId: finalCp.id,
          currentRound: finalCp.currentRound,
          status: finalCp.status,
        };
      }

      if (this.supervisor) {
        this.supervisor.logInfo({
          agentName: 'Orquestador Central',
          providerName: run.orchestratorProvider,
          modelId: run.orchestratorModel,
          operation: 'global_chat_run_finished',
          componentOrFile: `session:${sessionId}`,
          message: `Ejecución ${runId} finalizada con estado "${run.status}". ${completedOutputs.length} agente(s) completado(s).`,
          durationMs: Date.now() - Date.parse(run.createdAt),
          runId,
          taskId,
          sessionId,
        });
      }

      yield { event: 'run_done', run };
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      run.status = masterAbort.signal.aborted ? 'cancelled' : 'error';
      run.finishedAt = new Date().toISOString();
      run.finalSynthesis = msg;
      this.studioStore.saveGlobalSessionRun(sessionId, run);
      this.studioStore.upsertTask({
        ...taskRecord,
        status: run.status === 'cancelled' ? 'cancelled' : 'failed',
        progress: 100,
        finishedAt: run.finishedAt,
        durationMs: Date.now() - Date.parse(run.createdAt),
        error: msg,
      });
      if (this.continuity) {
        this.continuity.saveCheckpoint({
          taskId,
          run,
          currentRound: Math.max(1, run.rounds.length),
          projectPath,
          status: ctrl.userCancelledRun ? 'user_cancelled' : 'failed',
          completedAgentIds: [],
          failedAgentIds: selectedAgents.map((a) => a.id),
          cancelledByUser: ctrl.userCancelledRun,
        });
      }
      if (this.supervisor) {
        this.supervisor.observeIncident({
          agentName: 'Orquestador Central',
          providerName: run.orchestratorProvider,
          modelId: run.orchestratorModel,
          operation: 'global_chat_run_crash',
          componentOrFile: 'GlobalOrchestrator',
          rawError: msg,
          durationMs: Date.now() - Date.parse(run.createdAt),
          runId,
          taskId,
          sessionId,
          cancelledByUser: ctrl.userCancelledRun,
          internalAbort: !ctrl.userCancelledRun && masterAbort.signal.aborted,
        });
      }
      throw err;
    } finally {
      this.activeRuns.delete(runId);
    }
  }

  async *resumeFromCheckpoint(
    runId: string,
    options: { forceManualResume?: boolean; allowPaid?: boolean } = {},
    externalSignal?: AbortSignal
  ): AsyncGenerator<GlobalChatEvent> {
    if (!this.continuity) {
      throw new Error('Gestor de checkpoints no disponible en el servidor.');
    }
    const cp = this.continuity.getCheckpointByRunId(runId);
    if (!cp) {
      throw new Error(`No existe un checkpoint guardado para la ejecución ${runId}.`);
    }
    if (cp.cancelledByUser && !options.forceManualResume) {
      throw new Error(
        'La ejecución fue cancelada manualmente por el usuario y está protegida contra reinicio automático.'
      );
    }
    if (cp.repairAttemptCount >= cp.maxRepairAttempts && !options.forceManualResume) {
      throw new Error(
        `Presupuesto máximo de reanudación/reparación alcanzado (${cp.repairAttemptCount}/${cp.maxRepairAttempts}).`
      );
    }

    if (cp.cancelledByUser && options.forceManualResume) {
      cp.cancelledByUser = false;
      cp.status = 'interrupted';
    }
    this.continuity.incrementRepairAttempt(runId);
    const ctx = this.continuity.buildResumeContext(runId);
    const snapshot = ctx.checkpoint.snapshotRun;
    const completedSummary = Object.entries(ctx.completedOutputs)
      .map(([aid, out]) => `### Avance preservado de ${aid}:\n${compactTextForBudget(out, 1200)}`)
      .join('\n\n');

    const targetAgentIds =
      ctx.pendingAgentIds.length > 0
        ? ctx.pendingAgentIds
        : (snapshot.routingAssignments || []).map((r) => r.agentId);

    const resumedInstruction = completedSummary
      ? `${snapshot.instruction}\n\n[REANUDACIÓN DESDE CHECKPOINT ${ctx.checkpoint.id} · RONDA ${ctx.nextRound}]\nNO repitas el trabajo ya completado; continúa únicamente con los pasos pendientes usando estos avances preservados:\n${completedSummary}`
      : snapshot.instruction;

    for await (const ev of this.runStream(
      {
        sessionId: snapshot.sessionId,
        instruction: resumedInstruction,
        agentIds: targetAgentIds.length > 0 ? targetAgentIds : ['agent-developer'],
        mode: snapshot.mode,
        coordinationMode: snapshot.coordinationMode,
        allowWorkspaceWrite: snapshot.allowWorkspaceWrite,
        maxRounds: Math.max(1, snapshot.maxRounds - ctx.nextRound + 1),
        orchestratorProvider: snapshot.orchestratorProvider,
        orchestratorModel: snapshot.orchestratorModel,
        allowPaid: options.allowPaid,
        allowDuplicate: true,
      },
      externalSignal
    )) {
      yield ev;
    }
  }

  applyRunCodeToWorkspace(options: {
    runId: string;
    sessionId?: string;
    projectPath?: string;
  }): {
    appliedFiles: string[];
    projectPath: string;
    run: GlobalChatRun;
  } {
    const sessions = this.studioStore.listGlobalSessions();
    let targetSessionId = options.sessionId?.trim() || '';
    let targetRun: GlobalChatRun | undefined;

    if (targetSessionId) {
      const sess = this.studioStore.getGlobalSession(targetSessionId);
      targetRun = sess?.runs.find((r) => r.id === options.runId);
    }
    if (!targetRun) {
      for (const s of sessions) {
        const found = s.runs.find((r) => r.id === options.runId);
        if (found) {
          targetSessionId = s.id;
          targetRun = found;
          break;
        }
      }
    }
    if (!targetRun) {
      const active = this.activeRuns.get(options.runId)?.run;
      if (active) {
        targetRun = active;
        targetSessionId = active.sessionId;
      }
    }
    if (!targetRun) {
      throw new Error('No se encontró la ejecución de Chat Global solicitada.');
    }

    let resolvedProject =
      options.projectPath?.trim() ||
      this.workspace.getActivePath() ||
      '';
    if (resolvedProject) {
      resolvedProject = this.workspace.authorizeProject(resolvedProject);
    } else {
      resolvedProject = this.workspace.createSandboxProject(
        `minato-app-${Date.now().toString().slice(-4)}`
      );
    }

    const folderSet = new Set<string>();
    const fileMap = new Map<
      string,
      { path: string; action: 'create' | 'modify'; content: string }
    >();

    const roleOrder: Record<string, number> = {
      analyst: 1,
      documenter: 2,
      researcher: 3,
      auditor: 4,
      custom: 5,
      creative: 6,
      architect: 7,
      designer: 8,
      developer: 9,
    };

    const roundsToScan = [...(targetRun.rounds || [])].reverse();
    for (const round of roundsToScan) {
      const completed = (round.executions || [])
        .filter((e) => e.status === 'completed' && e.output.trim())
        .sort((a, b) => (roleOrder[a.role] || 0) - (roleOrder[b.role] || 0));
      for (const ex of completed) {
        const parsed = extractMinatoActions(ex.output, true);
        if (!parsed) continue;
        for (const f of parsed.folders) folderSet.add(f);
        for (const file of parsed.files) {
          fileMap.set(file.path, file);
        }
      }
      if (fileMap.size > 0) break;
    }

    if (targetRun.finalSynthesis?.trim()) {
      const synthParsed = extractMinatoActions(targetRun.finalSynthesis, true);
      if (synthParsed) {
        for (const f of synthParsed.folders) folderSet.add(f);
        for (const file of synthParsed.files) {
          if (!fileMap.has(file.path)) {
            fileMap.set(file.path, file);
          }
        }
      }
    }

    if (fileMap.size === 0) {
      throw new Error(
        'No se detectaron bloques de código con archivos aplicables en esta ejecución. Pide a los agentes que incluyan el código completo de index.html / archivos o activa "Escribir en Live Studio" antes de ejecutar.'
      );
    }

    for (const folder of folderSet) {
      try {
        this.workspace.safePath(folder, resolvedProject, false);
        const full = path.resolve(
          resolvedProject,
          ...folder.split(/[\\/]+/).filter(Boolean)
        );
        if (!fs.existsSync(full)) {
          this.workspace.createFolder(folder, true, resolvedProject, {
            agentId: 'orchestrator',
            agentName: 'Chat Global',
            summary: `Carpeta creada desde Chat Global: ${folder}`,
          });
        }
      } catch {
        // skip invalid folder paths safely
      }
    }

    const appliedFiles: string[] = [];
    for (const fileItem of fileMap.values()) {
      const target = this.workspace.safePath(fileItem.path, resolvedProject, false);
      const exists = fs.existsSync(target) && fs.statSync(target).isFile();
      if (exists) {
        this.workspace.saveFile(
          fileItem.path,
          fileItem.content,
          true,
          resolvedProject,
          {
            agentId: 'orchestrator',
            agentName: 'Chat Global',
            summary: `Aplicado desde Chat Global: ${fileItem.path}`,
          }
        );
      } else {
        this.workspace.createFile(
          fileItem.path,
          fileItem.content,
          true,
          resolvedProject,
          {
            agentId: 'orchestrator',
            agentName: 'Chat Global',
            summary: `Creado desde Chat Global: ${fileItem.path}`,
          }
        );
      }
      appliedFiles.push(fileItem.path);
    }

    const mergedTouched = Array.from(
      new Set([...(targetRun.touchedFiles || []), ...appliedFiles])
    );
    const updatedRun: GlobalChatRun = {
      ...targetRun,
      touchedFiles: mergedTouched,
    };
    if (targetSessionId) {
      this.studioStore.saveGlobalSessionRun(targetSessionId, updatedRun);
    }

    return {
      appliedFiles,
      projectPath: resolvedProject,
      run: updatedRun,
    };
  }
}

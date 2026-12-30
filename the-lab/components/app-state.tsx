"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import {
  DEFAULT_CAPABILITIES,
  fetchCapabilities,
  type ApiCapabilities,
  type ApiRankResponse,
} from "@/lib/api";
import { parseLegacyStoredRun } from "@/lib/contracts";
import SettingsDialog from "@/components/settings-dialog";
import Terminal from "@/components/terminal";

export type LogLevel = "INFO" | "SUCCESS" | "WARN" | "ERROR";

export interface OperationalLogEntry {
  id: number;
  timestamp: string;
  level: LogLevel;
  message: string;
}

export interface StoredRun {
  response: ApiRankResponse;
  submittedJd: string;
  source: "memory" | "legacy_session";
}

interface AppStateContextValue {
  capabilities: ApiCapabilities;
  capabilitiesSource: "live" | "fallback";
  capabilitiesWarning: string | null;
  capabilitiesLoading: boolean;
  refreshCapabilities: () => Promise<void>;

  /** Held strictly in React memory. Never persisted to storage, cookies, or logs. */
  apiKey: string;
  setApiKey: (key: string) => void;
  clearApiKey: () => void;

  /** In-memory active ranking run (never written to sessionStorage/localStorage). */
  currentRun: StoredRun | null;
  setCurrentRun: (response: ApiRankResponse, submittedJd: string) => void;
  clearCurrentRun: () => void;
  loadLegacySessionRun: () => StoredRun | null;

  /** Sanitized client operational logs (never contains raw JD, resumes, or credentials). */
  logs: OperationalLogEntry[];
  appendLog: (level: LogLevel, message: string) => void;
  clearLogs: () => void;

  settingsOpen: boolean;
  setSettingsOpen: (open: boolean) => void;
  terminalOpen: boolean;
  setTerminalOpen: (open: boolean) => void;
}

const AppStateContext = createContext<AppStateContextValue | null>(null);
const LEGACY_STORAGE_KEY = "sandbox_results";
const MAX_LOG_ENTRIES = 100;

let nextLogId = 1;

function formatLogTime(): string {
  const now = new Date();
  return now.toTimeString().slice(0, 8);
}

export function clearLegacySessionStorage(): void {
  try {
    sessionStorage.removeItem(LEGACY_STORAGE_KEY);
  } catch {
    /* storage unavailable */
  }
}

export function AppStateProvider({ children }: { children: ReactNode }) {
  const [capabilities, setCapabilities] = useState<ApiCapabilities>(DEFAULT_CAPABILITIES);
  const [capabilitiesSource, setCapabilitiesSource] = useState<"live" | "fallback">("fallback");
  const [capabilitiesWarning, setCapabilitiesWarning] = useState<string | null>(null);
  const [capabilitiesLoading, setCapabilitiesLoading] = useState<boolean>(true);

  const [apiKey, setApiKeyState] = useState<string>("");
  const [currentRun, setCurrentRunState] = useState<StoredRun | null>(null);
  const [logs, setLogs] = useState<OperationalLogEntry[]>([]);
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [terminalOpen, setTerminalOpen] = useState<boolean>(false);

  const appendLog = useCallback((level: LogLevel, message: string) => {
    const entry: OperationalLogEntry = {
      id: nextLogId++,
      timestamp: formatLogTime(),
      level,
      message,
    };
    setLogs((prev) => {
      const next = [...prev, entry];
      return next.length > MAX_LOG_ENTRIES ? next.slice(next.length - MAX_LOG_ENTRIES) : next;
    });
  }, []);

  const clearLogs = useCallback(() => {
    setLogs([]);
  }, []);

  const refreshCapabilities = useCallback(async () => {
    setCapabilitiesLoading(true);
    const result = await fetchCapabilities();
    setCapabilities(result.capabilities);
    setCapabilitiesSource(result.source);
    setCapabilitiesWarning(result.warning);
    setCapabilitiesLoading(false);

    if (result.source === "live") {
      appendLog(
        "INFO",
        `Capabilities loaded (API v${result.capabilities.version}, max ${result.capabilities.max_pdf_files} files, auth ${result.capabilities.auth_required ? "required" : "optional"}).`,
      );
    } else if (result.warning) {
      appendLog("WARN", result.warning);
    }
  }, [appendLog]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void refreshCapabilities();
    }, 0);
    return () => window.clearTimeout(timer);
  }, [refreshCapabilities]);

  const setApiKey = useCallback(
    (key: string) => {
      const trimmed = key.trim();
      setApiKeyState(trimmed);
      appendLog("INFO", trimmed ? "API Bearer key updated in memory (not persisted)." : "API Bearer key cleared from memory.");
    },
    [appendLog],
  );

  const clearApiKey = useCallback(() => {
    setApiKeyState("");
    appendLog("INFO", "API Bearer key cleared from memory.");
  }, [appendLog]);

  const setCurrentRun = useCallback((response: ApiRankResponse, submittedJd: string) => {
    // Explicitly remove any legacy persisted run so raw JD/evidence never lingers in storage.
    clearLegacySessionStorage();
    setCurrentRunState({
      response,
      submittedJd,
      source: "memory",
    });
  }, []);

  const clearCurrentRun = useCallback(() => {
    setCurrentRunState(null);
    clearLegacySessionStorage();
    appendLog("INFO", "Cleared active ranking results from memory and removed any legacy session data.");
  }, [appendLog]);

  const loadLegacySessionRun = useCallback((): StoredRun | null => {
    try {
      const raw = sessionStorage.getItem(LEGACY_STORAGE_KEY);
      const parsed = parseLegacyStoredRun(raw);
      if (!parsed) return null;
      return {
        response: parsed.response,
        submittedJd: parsed.submittedJd,
        source: "legacy_session",
      };
    } catch {
      return null;
    }
  }, []);

  const value = useMemo<AppStateContextValue>(
    () => ({
      capabilities,
      capabilitiesSource,
      capabilitiesWarning,
      capabilitiesLoading,
      refreshCapabilities,
      apiKey,
      setApiKey,
      clearApiKey,
      currentRun,
      setCurrentRun,
      clearCurrentRun,
      loadLegacySessionRun,
      logs,
      appendLog,
      clearLogs,
      settingsOpen,
      setSettingsOpen,
      terminalOpen,
      setTerminalOpen,
    }),
    [
      capabilities,
      capabilitiesSource,
      capabilitiesWarning,
      capabilitiesLoading,
      refreshCapabilities,
      apiKey,
      setApiKey,
      clearApiKey,
      currentRun,
      setCurrentRun,
      clearCurrentRun,
      loadLegacySessionRun,
      logs,
      appendLog,
      clearLogs,
      settingsOpen,
      terminalOpen,
    ],
  );

  return (
    <AppStateContext.Provider value={value}>
      {children}
      <SettingsDialog />
      <Terminal
        entries={logs}
        isVisible={terminalOpen}
        onClose={() => setTerminalOpen(false)}
        onClear={clearLogs}
      />
    </AppStateContext.Provider>
  );
}

export function useAppState(): AppStateContextValue {
  const ctx = useContext(AppStateContext);
  if (!ctx) {
    throw new Error("useAppState must be used within AppStateProvider.");
  }
  return ctx;
}

import React, { useCallback, useEffect, useState } from 'react';
import { BrowserRouter, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import { WorkspaceLayout } from './layouts/WorkspaceLayout';
import { HomePage } from './pages/HomePage';
import { AnalysisPage } from './pages/AnalysisPage';
import { SavedReportsPage } from './pages/SavedReportsPage';
import { ModelPerformancePage } from './pages/ModelPerformancePage';
import { AboutPage } from './pages/AboutPage';
import { ErrorBoundary } from './components/ErrorBoundary';
import { api } from './services/api';
import { AnalysisDetail, AnalysisSummary, HealthPayload } from './types';
import { useTheme } from './hooks/useTheme';

function AppShell() {
  const { dark, toggle } = useTheme();
  const location = useLocation();
  const navigate = useNavigate();

  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [backendStatus, setBackendStatus] = useState<'connecting' | 'online' | 'offline'>('connecting');
  const [history, setHistory] = useState<AnalysisSummary[]>([]);
  const [searchQuery, setSearchQuery] = useState('');
  const [pageTitle, setPageTitle] = useState('New Analysis');
  const [headerActions, setHeaderActions] = useState<React.ReactNode>(null);

  const refreshHistory = useCallback(async (q?: string) => {
    try {
      const res = await api.listAnalyses(q);
      setHistory(res.items);
    } catch {
      // backend might be temporarily unreachable
    }
  }, []);

  useEffect(() => {
    let active = true;
    let timer: number | null = null;
    let delayMs = 15000;

    const probe = async (isInitial: boolean) => {
      try {
        if (isInitial) await api.initWorkspace().catch(() => {});
        const h = await api.health();
        if (!active) return;
        setHealth(h);
        setBackendStatus('online');
        delayMs = 15000;
        if (isInitial) refreshHistory();
      } catch {
        if (!active) return;
        setBackendStatus('offline');
        timer = window.setTimeout(() => probe(false), delayMs);
        delayMs = Math.min(60000, delayMs * 2);
      }
    };

    probe(true);
    return () => {
      active = false;
      if (timer) window.clearTimeout(timer);
    };
  }, [refreshHistory]);

  useEffect(() => {
    const t = window.setTimeout(() => {
      refreshHistory(searchQuery);
    }, 180);
    return () => window.clearTimeout(t);
  }, [searchQuery, refreshHistory]);

  useEffect(() => {
    if (location.pathname === '/') setPageTitle('New Analysis');
    else if (location.pathname === '/reports') setPageTitle('Saved Reports');
    else if (location.pathname === '/performance') setPageTitle('Model Performance');
    else if (location.pathname === '/about') setPageTitle('About System');
  }, [location.pathname]);

  const handleRename = async (id: string, title: string) => {
    await api.renameAnalysis(id, title);
    await refreshHistory(searchQuery);
  };

  const handleDelete = async (id: string) => {
    await api.deleteAnalysis(id);
    await refreshHistory(searchQuery);
  };

  const handleReanalyze = async (id: string) => {
    const res = await api.reanalyze(id);
    await refreshHistory(searchQuery);
    navigate(`/analysis/${res.analysis_id}`);
  };

  const handleCreated = (_detail: AnalysisDetail) => {
    // History list is refreshed immediately after
  };

  return (
    <WorkspaceLayout
      pageTitle={pageTitle}
      headerActions={headerActions}
      history={history}
      searchQuery={searchQuery}
      onSearchChange={setSearchQuery}
      onRenameSession={handleRename}
      onDeleteSession={handleDelete}
      onReanalyzeSession={handleReanalyze}
      audioEnabled={health ? Boolean(health.limits.audio_enabled) : true}
      dark={dark}
      onToggleTheme={toggle}
    >
      {(backendStatus === 'connecting' || backendStatus === 'offline') && (
        <div className="border-b border-amber-200 bg-amber-50 px-4 py-2 text-center text-xs text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200">
          {backendStatus === 'connecting'
            ? 'REALVISION analysis server is starting. Please wait while the AI models are loading.'
            : 'The REALVISION AI analysis server is temporarily unavailable. Please try again later.'}{' '}
          {backendStatus === 'offline' && (
            <button
              type="button"
              onClick={() => {
                setBackendStatus('connecting');
                api
                  .health()
                  .then((h) => {
                    setHealth(h);
                    setBackendStatus('online');
                    refreshHistory(searchQuery);
                  })
                  .catch(() => setBackendStatus('offline'));
              }}
              className="ml-1 font-semibold underline hover:no-underline"
            >
              Retry Connection
            </button>
          )}
        </div>
      )}
      <ErrorBoundary resetKey={location.pathname} fallbackTitle="Unable to render this view">
        <Routes>
          <Route
            path="/"
            element={
              <HomePage
                health={health}
                onAnalysisCreated={handleCreated}
                onHistoryRefresh={() => refreshHistory(searchQuery)}
              />
            }
          />
          <Route
            path="/analysis/:id"
            element={
              <AnalysisPage
                onTitleChange={setPageTitle}
                onHeaderActions={setHeaderActions}
                onHistoryRefresh={() => refreshHistory(searchQuery)}
                onDeleteSession={handleDelete}
                onRenameSession={handleRename}
                onReanalyzeSession={handleReanalyze}
              />
            }
          />
          <Route
            path="/reports"
            element={
              <SavedReportsPage
                history={history}
                audioEnabled={Boolean(health?.limits.audio_enabled)}
                onDeleteSession={handleDelete}
                onReanalyzeSession={handleReanalyze}
              />
            }
          />
          <Route path="/performance" element={<ModelPerformancePage />} />
          <Route path="/about" element={<AboutPage />} />
          <Route
            path="*"
            element={
              <div className="mx-auto max-w-xl px-4 py-16 text-center">
                <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">Page not found</h2>
                <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
                  The requested page does not exist.
                </p>
                <a
                  href="/"
                  className="mt-4 inline-flex items-center rounded-md bg-[#4F46E5] px-3.5 py-2 text-xs font-medium text-white hover:bg-[#4338CA]"
                >
                  Return to New Analysis
                </a>
              </div>
            }
          />
        </Routes>
      </ErrorBoundary>
    </WorkspaceLayout>
  );
}

export default function App() {
  return (
    <ErrorBoundary fallbackTitle="REALVISION encountered an unexpected error">
      <BrowserRouter>
        <AppShell />
      </BrowserRouter>
    </ErrorBoundary>
  );
}

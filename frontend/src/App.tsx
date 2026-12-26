import React, { useCallback, useEffect, useState } from 'react';
import { BrowserRouter, Route, Routes, useLocation } from 'react-router-dom';
import { WorkspaceLayout } from './layouts/WorkspaceLayout';
import { HomePage } from './pages/HomePage';
import { AnalysisPage } from './pages/AnalysisPage';
import { SavedReportsPage } from './pages/SavedReportsPage';
import { ModelPerformancePage } from './pages/ModelPerformancePage';
import { AboutPage } from './pages/AboutPage';
import { api } from './services/api';
import { AnalysisDetail, AnalysisSummary, HealthPayload } from './types';
import { useTheme } from './hooks/useTheme';

function AppShell() {
  const { dark, toggle } = useTheme();
  const location = useLocation();

  const [health, setHealth] = useState<HealthPayload | null>(null);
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
    api.initWorkspace().finally(() => {
      api.health().then(setHealth).catch(() => {});
      refreshHistory();
    });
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
      dark={dark}
      onToggleTheme={toggle}
    >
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
            />
          }
        />
        <Route
          path="/reports"
          element={<SavedReportsPage history={history} onDeleteSession={handleDelete} />}
        />
        <Route path="/performance" element={<ModelPerformancePage />} />
        <Route path="/about" element={<AboutPage />} />
      </Routes>
    </WorkspaceLayout>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppShell />
    </BrowserRouter>
  );
}

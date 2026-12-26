import React, { useMemo, useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import {
  BarChart3,
  Check,
  FileText,
  Film,
  Image as ImageIcon,
  Info,
  Moon,
  PanelLeft,
  Pencil,
  Plus,
  Search,
  Sun,
  Trash2,
  X,
} from 'lucide-react';
import { TruePixelLogo } from '../components/Logo';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { AnalysisSummary } from '../types';
import { groupSessionsByDate } from '../utils/format';

interface WorkspaceLayoutProps {
  children: React.ReactNode;
  pageTitle?: string;
  headerActions?: React.ReactNode;
  history: AnalysisSummary[];
  searchQuery: string;
  onSearchChange: (q: string) => void;
  onRenameSession: (id: string, title: string) => Promise<void>;
  onDeleteSession: (id: string) => Promise<void>;
  dark: boolean;
  onToggleTheme: () => void;
}

export function WorkspaceLayout({
  children,
  pageTitle = 'New Analysis',
  headerActions,
  history,
  searchQuery,
  onSearchChange,
  onRenameSession,
  onDeleteSession,
  dark,
  onToggleTheme,
}: WorkspaceLayoutProps) {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [deleteTarget, setDeleteTarget] = useState<AnalysisSummary | null>(null);
  const [deleting, setDeleting] = useState(false);

  const location = useLocation();
  const navigate = useNavigate();

  const grouped = useMemo(() => groupSessionsByDate(history), [history]);

  const startRename = (e: React.MouseEvent, item: AnalysisSummary) => {
    e.preventDefault();
    e.stopPropagation();
    setEditingId(item.id);
    setEditingTitle(item.title);
  };

  const commitRename = async (id: string) => {
    const trimmed = editingTitle.trim();
    setEditingId(null);
    if (!trimmed) return;
    await onRenameSession(id, trimmed);
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    try {
      await onDeleteSession(deleteTarget.id);
      if (location.pathname === `/analysis/${deleteTarget.id}`) {
        navigate('/');
      }
      setDeleteTarget(null);
    } finally {
      setDeleting(false);
    }
  };

  const navLinkClass = (active: boolean) =>
    `flex items-center gap-2.5 rounded-md px-2.5 py-2 text-[13px] font-medium transition-colors ${
      active
        ? 'bg-slate-200/70 text-slate-900 dark:bg-slate-800 dark:text-slate-100'
        : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800/60 dark:hover:text-slate-100'
    }`;

  const sidebarContent = (
    <div className="flex h-full flex-col bg-white dark:bg-[#0F172A]">
      {/* Brand header */}
      <div className="flex h-14 shrink-0 items-center justify-between border-b border-slate-200 px-3.5 dark:border-slate-800">
        <Link
          to="/"
          onClick={() => setMobileOpen(false)}
          className="flex items-center gap-2.5 text-sm font-semibold tracking-tight text-slate-900 dark:text-slate-100"
        >
          <TruePixelLogo size={24} />
          <span>TRUEPIXEL</span>
        </Link>
        <button
          onClick={() => setMobileOpen(false)}
          className="rounded-md p-1 text-slate-500 hover:bg-slate-100 lg:hidden dark:hover:bg-slate-800"
          aria-label="Close navigation"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Primary action + Search */}
      <div className="space-y-2.5 p-3">
        <button
          onClick={() => {
            navigate('/');
            setMobileOpen(false);
          }}
          className="flex w-full items-center justify-center gap-2 rounded-md bg-[#4F46E5] px-3 py-2 text-[13px] font-medium text-white shadow-sm transition-colors hover:bg-[#4338CA]"
        >
          <Plus className="h-4 w-4" />
          New Analysis
        </button>

        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-400" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Search history…"
            className="w-full rounded-md border border-slate-200 bg-[#F8FAFC] py-1.5 pl-8 pr-7 text-[13px] text-slate-900 placeholder:text-slate-400 focus:border-[#4F46E5] focus:outline-none focus:ring-1 focus:ring-[#4F46E5] dark:border-slate-700/80 dark:bg-slate-900 dark:text-slate-100"
          />
          {searchQuery && (
            <button
              onClick={() => onSearchChange('')}
              className="absolute right-2 top-2 text-slate-400 hover:text-slate-600 dark:hover:text-slate-200"
              aria-label="Clear search"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Primary links */}
      <div className="space-y-0.5 px-3 pb-2">
        <Link
          to="/reports"
          onClick={() => setMobileOpen(false)}
          className={navLinkClass(location.pathname === '/reports')}
        >
          <FileText className="h-4 w-4 shrink-0" />
          Saved Reports
        </Link>
        <Link
          to="/performance"
          onClick={() => setMobileOpen(false)}
          className={navLinkClass(location.pathname === '/performance')}
        >
          <BarChart3 className="h-4 w-4 shrink-0" />
          Model Performance
        </Link>
        <Link
          to="/about"
          onClick={() => setMobileOpen(false)}
          className={navLinkClass(location.pathname === '/about')}
        >
          <Info className="h-4 w-4 shrink-0" />
          About System
        </Link>
      </div>

      <div className="mx-3 border-t border-slate-200 dark:border-slate-800" />

      {/* Recent history */}
      <div className="flex-1 overflow-y-auto px-3 py-3">
        <div className="mb-2 px-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Recent Analyses
        </div>

        {grouped.length === 0 ? (
          <p className="px-1 py-4 text-xs text-slate-400">
            {searchQuery ? 'No matching sessions found.' : 'No saved analyses yet. Upload an image or video to begin.'}
          </p>
        ) : (
          <div className="space-y-4">
            {grouped.map((group) => (
              <div key={group.label}>
                <div className="mb-1 px-1.5 text-[11px] font-medium text-slate-400 dark:text-slate-500">
                  {group.label}
                </div>
                <div className="space-y-0.5">
                  {group.items.map((item) => {
                    const active = location.pathname === `/analysis/${item.id}`;
                    const isEditing = editingId === item.id;

                    return (
                      <div
                        key={item.id}
                        className={`group flex items-center gap-1 rounded-md px-2 py-1.5 text-[13px] transition-colors ${
                          active
                            ? 'bg-indigo-50 text-[#4F46E5] dark:bg-indigo-950/40 dark:text-indigo-300'
                            : 'text-slate-700 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800/60'
                        }`}
                      >
                        {item.media_type === 'video' ? (
                          <Film className="h-3.5 w-3.5 shrink-0 opacity-70" />
                        ) : (
                          <ImageIcon className="h-3.5 w-3.5 shrink-0 opacity-70" />
                        )}

                        {isEditing ? (
                          <div className="flex min-w-0 flex-1 items-center gap-1">
                            <input
                              autoFocus
                              value={editingTitle}
                              onChange={(e) => setEditingTitle(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter') commitRename(item.id);
                                if (e.key === 'Escape') setEditingId(null);
                              }}
                              className="min-w-0 flex-1 rounded border border-[#4F46E5] bg-white px-1.5 py-0.5 text-xs text-slate-900 focus:outline-none dark:bg-slate-900 dark:text-slate-100"
                            />
                            <button
                              onClick={() => commitRename(item.id)}
                              className="rounded p-0.5 text-emerald-600 hover:bg-emerald-50 dark:hover:bg-emerald-950"
                              aria-label="Save title"
                            >
                              <Check className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        ) : (
                          <>
                            <Link
                              to={`/analysis/${item.id}`}
                              onClick={() => setMobileOpen(false)}
                              className="min-w-0 flex-1 truncate font-medium"
                              title={item.title}
                            >
                              {item.title}
                            </Link>
                            <div className="hidden shrink-0 items-center gap-0.5 group-hover:flex">
                              <button
                                onClick={(e) => startRename(e, item)}
                                className="rounded p-1 text-slate-400 hover:bg-slate-200/70 hover:text-slate-700 dark:hover:bg-slate-700 dark:hover:text-slate-200"
                                aria-label="Rename session"
                              >
                                <Pencil className="h-3 w-3" />
                              </button>
                              <button
                                onClick={(e) => {
                                  e.preventDefault();
                                  e.stopPropagation();
                                  setDeleteTarget(item);
                                }}
                                className="rounded p-1 text-slate-400 hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/60 dark:hover:text-red-400"
                                aria-label="Delete session"
                              >
                                <Trash2 className="h-3 w-3" />
                              </button>
                            </div>
                          </>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Footer */}
      <div className="shrink-0 border-t border-slate-200 px-3.5 py-2.5 dark:border-slate-800">
        <div className="flex items-center justify-between">
          <div>
            <div className="text-[12px] font-semibold text-slate-700 dark:text-slate-300">
              Team Null Pointer
            </div>
            <div className="text-[11px] text-slate-400">Detect · Localize · Explain · Verify</div>
          </div>
          <button
            onClick={onToggleTheme}
            className="rounded-md border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
            aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'}
            title={dark ? 'Light mode' : 'Dark mode'}
          >
            {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex h-screen overflow-hidden bg-[#F8FAFC] dark:bg-[#0B1120]">
      {/* Desktop sidebar */}
      <aside
        className={`hidden shrink-0 border-r border-slate-200 transition-[width] duration-200 lg:block dark:border-slate-800 ${
          sidebarOpen ? 'w-[268px]' : 'w-0 overflow-hidden border-r-0'
        }`}
      >
        <div className="h-full w-[268px]">{sidebarContent}</div>
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div className="fixed inset-0 bg-slate-900/40" onClick={() => setMobileOpen(false)} />
          <div className="relative z-50 h-full w-[268px] border-r border-slate-200 shadow-xl dark:border-slate-800">
            {sidebarContent}
          </div>
        </div>
      )}

      {/* Main area */}
      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-slate-200 bg-white px-4 dark:border-slate-800 dark:bg-[#0F172A]">
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              onClick={() => setSidebarOpen((s) => !s)}
              className="hidden rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900 lg:inline-flex dark:hover:bg-slate-800 dark:hover:text-slate-100"
              aria-label="Toggle sidebar"
              title="Toggle sidebar"
            >
              <PanelLeft className="h-4 w-4" />
            </button>
            <button
              onClick={() => setMobileOpen(true)}
              className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 lg:hidden dark:hover:bg-slate-800"
              aria-label="Open navigation"
            >
              <PanelLeft className="h-4 w-4" />
            </button>
            <h1 className="truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
              {pageTitle}
            </h1>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            {headerActions}
            <button
              onClick={onToggleTheme}
              className="rounded-md border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
              aria-label="Toggle theme"
              title={dark ? 'Switch to light mode' : 'Switch to dark mode'}
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main className="flex-1 overflow-y-auto">{children}</main>
      </div>

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete analysis session?"
        description={`This will permanently remove "${deleteTarget?.title ?? ''}" along with its saved forensic visualizations and report records.`}
        confirmLabel="Delete permanently"
        onConfirm={confirmDelete}
        onCancel={() => setDeleteTarget(null)}
        busy={deleting}
      />
    </div>
  );
}

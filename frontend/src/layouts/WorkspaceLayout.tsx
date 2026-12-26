import React, { useMemo, useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import {
  AudioLines,
  BarChart3,
  Check,
  ChevronDown,
  ChevronRight,
  Download,
  FileText,
  Film,
  Image as ImageIcon,
  Info,
  Loader2,
  Moon,
  PanelLeft,
  Pencil,
  Plus,
  RefreshCw,
  Search,
  Sun,
  Trash2,
  X,
} from 'lucide-react';
import { TruePixelLogo } from '../components/Logo';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { DuplicateNameModal } from '../components/DuplicateNameModal';
import { api, DuplicateTitleApiError } from '../services/api';
import { AnalysisSummary, MediaType } from '../types';
import { formatRelativeDate } from '../utils/format';

interface WorkspaceLayoutProps {
  children: React.ReactNode;
  pageTitle?: string;
  headerActions?: React.ReactNode;
  history: AnalysisSummary[];
  searchQuery: string;
  onSearchChange: (q: string) => void;
  onRenameSession: (id: string, title: string) => Promise<void>;
  onDeleteSession: (id: string) => Promise<void>;
  onReanalyzeSession: (id: string) => Promise<void>;
  audioEnabled?: boolean;
  dark: boolean;
  onToggleTheme: () => void;
}

const SIDEBAR_STORAGE_KEY = 'truepixel_sidebar_prefs_v1';
const INITIAL_CATEGORY_LIMIT = 5;

interface SidebarPrefs {
  sidebarOpen: boolean;
  expanded: { image: boolean; video: boolean; audio: boolean };
}

function loadSidebarPrefs(): SidebarPrefs {
  try {
    const raw = localStorage.getItem(SIDEBAR_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<SidebarPrefs>;
      return {
        sidebarOpen: typeof parsed.sidebarOpen === 'boolean' ? parsed.sidebarOpen : true,
        expanded: {
          image: typeof parsed.expanded?.image === 'boolean' ? parsed.expanded.image : true,
          video: typeof parsed.expanded?.video === 'boolean' ? parsed.expanded.video : true,
          audio: typeof parsed.expanded?.audio === 'boolean' ? parsed.expanded.audio : true,
        },
      };
    }
  } catch {
    // ignore storage errors
  }
  return { sidebarOpen: true, expanded: { image: true, video: true, audio: true } };
}

function saveSidebarPrefs(prefs: SidebarPrefs): void {
  try {
    localStorage.setItem(SIDEBAR_STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // ignore storage errors
  }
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
  onReanalyzeSession,
  audioEnabled = false,
  dark,
  onToggleTheme,
}: WorkspaceLayoutProps) {
  const initialPrefs = useMemo(() => loadSidebarPrefs(), []);
  const [sidebarOpen, setSidebarOpen] = useState(initialPrefs.sidebarOpen);
  const [expanded, setExpanded] = useState(initialPrefs.expanded);
  const [showAll, setShowAll] = useState<Record<MediaType, boolean>>({
    image: false,
    video: false,
    audio: false,
  });
  const [mediaFilter, setMediaFilter] = useState<'all' | MediaType>('all');
  const [mobileOpen, setMobileOpen] = useState(false);

  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [dupModal, setDupModal] = useState<{
    open: boolean;
    id: string;
    message: string;
    attempted: string;
    suggestions: string[];
  }>({ open: false, id: '', message: '', attempted: '', suggestions: [] });
  const [dupBusy, setDupBusy] = useState(false);

  const [deleteTarget, setDeleteTarget] = useState<AnalysisSummary | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [reanalyzingId, setReanalyzingId] = useState<string | null>(null);

  const location = useLocation();
  const navigate = useNavigate();

  const updateSidebarOpen = (updater: (prev: boolean) => boolean) => {
    setSidebarOpen((prev) => {
      const next = updater(prev);
      saveSidebarPrefs({ sidebarOpen: next, expanded });
      return next;
    });
  };

  const toggleCategory = (cat: MediaType) => {
    setExpanded((prev) => {
      const next = { ...prev, [cat]: !prev[cat] };
      saveSidebarPrefs({ sidebarOpen, expanded: next });
      return next;
    });
  };

  const hasAudioItems = useMemo(() => history.some((h) => h.media_type === 'audio'), [history]);
  const showAudioCategory = audioEnabled || hasAudioItems;

  const byCategory = useMemo(() => {
    const sortFn = (a: AnalysisSummary, b: AnalysisSummary) => {
      const tb = new Date(b.updated_at || b.created_at).getTime() || 0;
      const ta = new Date(a.updated_at || a.created_at).getTime() || 0;
      return tb - ta;
    };
    return {
      image: history.filter((h) => h.media_type === 'image').sort(sortFn),
      video: history.filter((h) => h.media_type === 'video').sort(sortFn),
      audio: history.filter((h) => h.media_type === 'audio').sort(sortFn),
    };
  }, [history]);

  const startRename = (e: React.MouseEvent, item: AnalysisSummary) => {
    e.preventDefault();
    e.stopPropagation();
    setEditingId(item.id);
    setEditingTitle(item.title);
  };

  const commitRename = async (id: string, titleOverride?: string) => {
    const trimmed = (titleOverride ?? editingTitle).trim();
    if (!trimmed) {
      setEditingId(null);
      return;
    }
    try {
      await onRenameSession(id, trimmed);
      setEditingId(null);
      setDupModal((d) => ({ ...d, open: false }));
    } catch (err) {
      if (err instanceof DuplicateTitleApiError) {
        setEditingId(null);
        setDupModal({
          open: true,
          id,
          message: err.message,
          attempted: trimmed,
          suggestions: err.suggestions,
        });
      } else {
        setEditingId(null);
      }
    }
  };

  const handleQuickReanalyze = async (e: React.MouseEvent, item: AnalysisSummary) => {
    e.preventDefault();
    e.stopPropagation();
    if (reanalyzingId) return;
    setReanalyzingId(item.id);
    try {
      await onReanalyzeSession(item.id);
      setMobileOpen(false);
    } finally {
      setReanalyzingId(null);
    }
  };

  const handleQuickPdf = async (e: React.MouseEvent, item: AnalysisSummary) => {
    e.preventDefault();
    e.stopPropagation();
    try {
      await api.downloadReport(item.id, `TRUEPIXEL_Report_${item.id.slice(0, 8)}.pdf`);
    } catch {
      // handled on analysis detail page if needed
    }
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

  const renderCategory = (
    cat: MediaType,
    label: string,
    Icon: React.FC<{ className?: string }>
  ) => {
    if (mediaFilter !== 'all' && mediaFilter !== cat) return null;
    const allItems = byCategory[cat];
    const isExpanded = expanded[cat];
    const limitApplied = !searchQuery.trim() && !showAll[cat];
    const visibleItems = limitApplied ? allItems.slice(0, INITIAL_CATEGORY_LIMIT) : allItems;
    const hasMore = !searchQuery.trim() && allItems.length > INITIAL_CATEGORY_LIMIT;

    return (
      <div key={cat} className="space-y-1">
        <button
          type="button"
          onClick={() => toggleCategory(cat)}
          className="flex w-full items-center justify-between rounded-md px-1.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-800 dark:text-slate-400 dark:hover:bg-slate-800/60 dark:hover:text-slate-200"
        >
          <span className="flex items-center gap-1.5">
            {isExpanded ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
            <Icon className="h-3 w-3" />
            <span>{label}</span>
          </span>
          <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium tabular-nums text-slate-500 dark:bg-slate-800 dark:text-slate-400">
            {allItems.length}
          </span>
        </button>

        {isExpanded && (
          <div className="space-y-0.5 pl-1">
            {visibleItems.length === 0 ? (
              <p className="px-2 py-1.5 text-[11px] text-slate-400">
                {searchQuery ? 'No matches.' : `No ${cat} analyses yet.`}
              </p>
            ) : (
              visibleItems.map((item) => {
                const active = location.pathname === `/analysis/${item.id}`;
                const isEditing = editingId === item.id;
                const isBusy = reanalyzingId === item.id;

                return (
                  <div
                    key={item.id}
                    className={`group flex items-center gap-1.5 rounded-md px-2 py-1.5 text-[12px] transition-colors ${
                      active
                        ? 'bg-indigo-50 text-[#4F46E5] dark:bg-indigo-950/40 dark:text-indigo-300'
                        : 'text-slate-700 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800/60'
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5 shrink-0 opacity-70" />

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
                          className="min-w-0 flex-1"
                          title={`${item.title}${item.revision_number && item.revision_number > 1 ? ` (Rev ${item.revision_number})` : ''}`}
                        >
                          <div className="truncate font-medium leading-tight">{item.title}</div>
                          <div className="truncate text-[10px] text-slate-400">
                            {formatRelativeDate(item.updated_at || item.created_at)}
                            {item.revision_number && item.revision_number > 1 ? ` · Rev ${item.revision_number}` : ''}
                          </div>
                        </Link>
                        <div className="hidden shrink-0 items-center gap-0.5 group-hover:flex">
                          {item.status === 'completed' && item.has_original_media !== false && (
                            <button
                              onClick={(e) => handleQuickReanalyze(e, item)}
                              disabled={Boolean(reanalyzingId)}
                              className="rounded p-1 text-slate-400 hover:bg-slate-200/70 hover:text-[#4F46E5] disabled:opacity-40 dark:hover:bg-slate-700 dark:hover:text-indigo-300"
                              aria-label="Re-analyze"
                              title="Re-analyze with latest pipeline"
                            >
                              {isBusy ? <Loader2 className="h-3 w-3 animate-spin" /> : <RefreshCw className="h-3 w-3" />}
                            </button>
                          )}
                          {item.status === 'completed' && (
                            <button
                              onClick={(e) => handleQuickPdf(e, item)}
                              className="rounded p-1 text-slate-400 hover:bg-slate-200/70 hover:text-slate-700 dark:hover:bg-slate-700 dark:hover:text-slate-200"
                              aria-label="Download PDF report"
                              title="Download PDF"
                            >
                              <Download className="h-3 w-3" />
                            </button>
                          )}
                          <button
                            onClick={(e) => startRename(e, item)}
                            className="rounded p-1 text-slate-400 hover:bg-slate-200/70 hover:text-slate-700 dark:hover:bg-slate-700 dark:hover:text-slate-200"
                            aria-label="Rename session"
                            title="Rename"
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
                            title="Delete"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        </div>
                      </>
                    )}
                  </div>
                );
              })
            )}

            {hasMore && (
              <button
                type="button"
                onClick={() => setShowAll((prev) => ({ ...prev, [cat]: !prev[cat] }))}
                className="w-full rounded px-2 py-1 text-left text-[11px] font-medium text-[#4F46E5] hover:bg-indigo-50 dark:text-indigo-400 dark:hover:bg-indigo-950/30"
              >
                {showAll[cat] ? 'Show less' : `Show ${allItems.length - INITIAL_CATEGORY_LIMIT} more`}
              </button>
            )}
          </div>
        )}
      </div>
    );
  };

  const sidebarContent = (
    <div className="flex h-full flex-col bg-white dark:bg-[#0F172A]">
      {/* TOP SECTION: Brand header */}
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

      {/* TOP SECTION: Primary action + Search */}
      <div className="shrink-0 space-y-2.5 p-3">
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

        {/* Media filter pills */}
        <div className="flex flex-wrap gap-1">
          {(['all', 'image', 'video', ...(showAudioCategory ? ['audio'] : [])] as Array<'all' | MediaType>).map((f) => (
            <button
              key={f}
              type="button"
              onClick={() => setMediaFilter(f)}
              className={`rounded px-2 py-0.5 text-[10px] font-medium capitalize transition-colors ${
                mediaFilter === f
                  ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
                  : 'bg-slate-100 text-slate-600 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-400 dark:hover:bg-slate-700'
              }`}
            >
              {f === 'all' ? 'All' : `${f}s`}
            </button>
          ))}
        </div>
      </div>

      {/* Primary links moved to bottom fixed section */}

      <div className="mx-3 border-t border-slate-200 dark:border-slate-800" />

      {/* MIDDLE SCROLLABLE SECTION: Categorized Recent History */}
      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto px-3 py-3">
        {renderCategory('image', 'Image Analyses', ImageIcon)}
        {renderCategory('video', 'Video Analyses', Film)}
        {showAudioCategory && renderCategory('audio', 'Audio Analyses', AudioLines)}
      </div>

      {/* BOTTOM FIXED NAVIGATION SECTION */}
      <div className="shrink-0 border-t border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F172A]">
        <nav className="space-y-0.5 px-3 py-2" aria-label="Secondary navigation">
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
        </nav>

        <div className="border-t border-slate-200 px-3.5 py-2.5 dark:border-slate-800">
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
    </div>
  );

  return (
    <div className="flex h-screen overflow-hidden bg-[#F8FAFC] dark:bg-[#0B1120]">
      {/* Desktop sidebar */}
      <aside
        className={`hidden shrink-0 border-r border-slate-200 transition-[width] duration-200 lg:block dark:border-slate-800 ${
          sidebarOpen ? 'w-[280px]' : 'w-0 overflow-hidden border-r-0'
        }`}
      >
        <div className="h-full w-[280px]">{sidebarContent}</div>
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div className="fixed inset-0 bg-slate-900/40" onClick={() => setMobileOpen(false)} />
          <div className="relative z-50 h-full w-[280px] border-r border-slate-200 shadow-xl dark:border-slate-800">
            {sidebarContent}
          </div>
        </div>
      )}

      {/* Main area */}
      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-slate-200 bg-white px-4 dark:border-slate-800 dark:bg-[#0F172A]">
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              onClick={() => updateSidebarOpen((s) => !s)}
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

      <DuplicateNameModal
        key={dupModal.attempted + dupModal.id}
        open={dupModal.open}
        message={dupModal.message}
        attemptedTitle={dupModal.attempted}
        suggestions={dupModal.suggestions}
        busy={dupBusy}
        onCancel={() => setDupModal((d) => ({ ...d, open: false }))}
        onSelect={async (newTitle) => {
          setDupBusy(true);
          try {
            await commitRename(dupModal.id, newTitle);
          } finally {
            setDupBusy(false);
          }
        }}
      />
    </div>
  );
}

/* 光影智选 · PhotoCull AI — Offline Darkroom Frontend */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    summary: null,
    activeTab: "groups", // groups | all | staging
    keepPerGroup: 2,
    similarityThreshold: 0.78,
    timeWindowSec: 90,
    clusterMode: "hybrid",
    maxGroupSize: 20,
    weights: { focus: 42, eye: 32, smile: 14, exposure: 12 },

    // Groups view
    groupFilter: "multi",
    inGroupFilter: "all",
    groupSort: "rank",
    centerViewMode: "grid", // grid | loupe
    hideLeft: false,
    hideRight: false,
    groupOffset: 0,
    groupLimit: 200,
    groupTotal: 0,
    groups: [],
    activeGroupId: null,
    groupPhotos: [],
    selectedPhotoId: null,

    // In-workspace Loupe zoom/pan
    loupeZoom: 1,
    loupePanX: 0,
    loupePanY: 0,
    loupeDragging: false,
    loupeDragStartX: 0,
    loupeDragStartY: 0,

    // All photos view
    allFilter: "all",
    allSort: "time",
    allOffset: 0,
    allLimit: 100,
    allTotal: 0,
    allPhotos: [],

    // Scan polling
    scanTimer: null,

    // Undo stack for Ctrl+Z
    undoStack: [],

    // Lightbox & Compare
    lbOpen: false,
    lbZoom: 1,
    lbPanX: 0,
    lbPanY: 0,
    lbDragging: false,
    lbDragStartX: 0,
    lbDragStartY: 0,

    cmpOpen: false,
    cmpZoom: 1,
    cmpPanX: 0,
    cmpPanY: 0,
    cmpDragging: false,
    cmpDragStartX: 0,
    cmpDragStartY: 0,
    cmpPhotos: [],

    // AI Retouch Studio
    retouchPresets: [],
    oneClickModes: {},
    defaultRecipe: null,
    retouchRecipe: null,
    retouchListFilter: "keep",
    retouchOffset: 0,
    retouchLimit: 100,
    retouchTotal: 0,
    retouchPhotos: [],
    retouchPhotoId: null,
    retouchSplitEnabled: true,
    retouchSplitPct: 50,
    retouchSplitDragging: false,
    retouchZoom: 1,
    retouchPanX: 0,
    retouchPanY: 0,
    retouchPanning: false,
    retouchPanStartX: 0,
    retouchPanStartY: 0,
    retouchAbortCtrl: null,
    retouchDebounceTimer: null,
    retouchPreviewObjUrl: null,
    retouchExportTimer: null,
  };

  // -------------------- Helpers --------------------

  async function api(url, opts = {}) {
    let res;
    try {
      res = await fetch(url, {
        headers: { "Content-Type": "application/json" },
        ...opts,
      });
    } catch (_) {
      throw new Error("无法连接本地服务，请确认程序未关闭或重新打开「光影智选」");
    }
    if (!res.ok) {
      let msg = `请求失败 (${res.status})`;
      try {
        const err = await res.json();
        if (err.detail) msg = err.detail;
      } catch (_) {}
      throw new Error(msg);
    }
    return res.json();
  }

  function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return "0 MB";
    const mb = bytes / (1024 * 1024);
    if (mb < 1024) return `${mb.toFixed(mb >= 100 ? 0 : 1)} MB`;
    return `${(mb / 1024).toFixed(2)} GB`;
  }

  function formatTimeShort(ts) {
    if (!ts) return "-";
    const d = new Date(ts * 1000);
    const pad = (n) => String(n).padStart(2, "0");
    return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  function formatDateTime(ts) {
    if (!ts) return "-";
    const d = new Date(ts * 1000);
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function toast(msg, type = "info", duration = 3000) {
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    $("toastContainer").appendChild(el);
    setTimeout(() => el.remove(), duration);
  }

  function askConfirm(title, message, okLabel = "确认执行", isDanger = true) {
    return new Promise((resolve) => {
      $("confirmTitle").textContent = title;
      $("confirmMessage").textContent = message;
      const okBtn = $("confirmOkBtn");
      okBtn.textContent = okLabel;
      okBtn.className = isDanger ? "btn btn-danger" : "btn btn-primary";
      $("confirmModal").classList.remove("hidden");

      const cleanup = (val) => {
        $("confirmModal").classList.add("hidden");
        okBtn.onclick = null;
        $("confirmCancelBtn").onclick = null;
        resolve(val);
      };
      okBtn.onclick = () => cleanup(true);
      $("confirmCancelBtn").onclick = () => cleanup(false);
    });
  }

  function tagClass(tag) {
    if (["焦点最佳", "睁眼", "微笑"].includes(tag)) return "tag-good";
    if (["闭眼", "糊片"].includes(tag)) return "tag-bad";
    if (["半睁", "过曝", "欠曝"].includes(tag)) return "tag-warn";
    return "";
  }

  // -------------------- Init & Navigation --------------------

  async function init() {
    bindEvents();
    // Silent client heartbeat for clean auto-shutdown when browser closes
    const sendHeartbeat = () => fetch("/api/heartbeat", { method: "POST" }).catch(() => {});
    sendHeartbeat();
    setInterval(sendHeartbeat, 10000);
    window.addEventListener("focus", sendHeartbeat);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) sendHeartbeat();
    });
    await loadRecentFolders();

    // Check if backend already opened a project (e.g., via --folder CLI arg)
    try {
      const summary = await api("/api/project/summary");
      if (summary && summary.loaded) {
        applySummary(summary);
        showWorkspace();
        const scan = await api("/api/scan/status");
        if (scan.status === "running") {
          startScanPolling();
        } else if (summary.active_photos > 0 || summary.staged_photos > 0) {
          await loadGroups(true);
        } else if (summary.root_dir) {
          $("inputFolderPath").value = summary.root_dir;
          await triggerScan(summary.root_dir);
        }
      }
    } catch (_) {}
  }

  function showWelcome() {
    $("welcomeView").classList.remove("hidden");
    $("workspaceView").classList.add("hidden");
    $("projectPill").classList.add("hidden");
    $("topbarControls").classList.add("hidden");
    $("topStatsPill").classList.add("hidden");
    $("viewTabs").classList.add("hidden");
    $("btnMoveStaging").classList.add("hidden");
    $("btnExportXmp").classList.add("hidden");
    loadRecentFolders();
  }

  function showWorkspace() {
    $("welcomeView").classList.add("hidden");
    $("workspaceView").classList.remove("hidden");
    $("projectPill").classList.remove("hidden");
    $("topbarControls").classList.remove("hidden");
    $("topStatsPill").classList.remove("hidden");
    $("viewTabs").classList.remove("hidden");
    $("btnMoveStaging").classList.remove("hidden");
    $("btnExportXmp").classList.remove("hidden");
  }

  function applySummary(summary) {
    state.summary = summary;
    if (summary.folder_name) $("topFolderName").textContent = summary.folder_name;
    $("statKeep").textContent = summary.keep_count ?? 0;
    $("statReject").textContent = summary.reject_count ?? 0;
    $("statReclaim").textContent = formatBytes(summary.reclaim_bytes ?? 0);
    $("stagingTabBadge").textContent = summary.staged_photos ?? 0;
    $("cntMulti").textContent = summary.multi_groups ?? 0;
    $("cntAll").textContent = summary.total_groups ?? 0;
    $("cntSingle").textContent = summary.singleton_groups ?? 0;

    if (summary.settings) {
      if (summary.settings.keep_per_group) {
        state.keepPerGroup = Number(summary.settings.keep_per_group);
        syncSegActive("segKeepN", String(state.keepPerGroup));
      }
      if (summary.settings.similarity_threshold) {
        state.similarityThreshold = Number(summary.settings.similarity_threshold);
        syncSegActive("segCluster", String(state.similarityThreshold));
      }
      if (summary.settings.mode) {
        state.clusterMode = summary.settings.mode;
        syncSegActive("segMode", state.clusterMode);
      }
      if (summary.settings.max_group_size !== undefined) {
        state.maxGroupSize = Number(summary.settings.max_group_size);
      }
      if (summary.settings.time_window_sec !== undefined) {
        state.timeWindowSec = Number(summary.settings.time_window_sec);
      }
      if (summary.settings.weights) {
        state.weights = { ...state.weights, ...summary.settings.weights };
      }
    }
  }

  function syncSegActive(containerId, val) {
    const el = $(containerId);
    if (!el) return;
    el.querySelectorAll("button").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.val === val);
    });
  }

  // -------------------- Recent Folders & Scanning --------------------

  async function loadRecentFolders() {
    try {
      const data = await api("/api/recent-folders");
      const list = data.folders || [];
      const container = $("recentList");
      if (!list.length) {
        container.innerHTML = `<div class="empty-hint">暂无历史项目，选择上方文件夹即可开始。</div>`;
        return;
      }
      container.innerHTML = list
        .map(
          (f) => `
          <div class="recent-item" data-path="${escapeHtml(f.path)}">
            <div class="recent-name">${escapeHtml(f.name)}</div>
            <div class="recent-path" title="${escapeHtml(f.path)}">${escapeHtml(f.path)}</div>
            <div class="recent-meta">保留 ${f.keep_count || 0} · 淘汰 ${f.reject_count || 0} · ${formatBytes(f.active_bytes || 0)}</div>
          </div>`
        )
        .join("");

      container.querySelectorAll(".recent-item").forEach((item) => {
        item.onclick = () => {
          $("inputFolderPath").value = item.dataset.path;
          triggerScan(item.dataset.path);
        };
      });
    } catch (_) {}
  }

  async function triggerScan(folderPath) {
    const rootDir = (folderPath || $("inputFolderPath").value || "").trim();
    if (!rootDir) {
      toast("请先输入或选择照片文件夹", "warn");
      return;
    }

    const keepN = Number($("welcomeKeepN").value || state.keepPerGroup || 2);
    const mode = $("welcomeMode").value || state.clusterMode || "hybrid";
    const recursive = $("chkRecursive").checked;

    state.keepPerGroup = keepN;
    state.clusterMode = mode;

    try {
      await api("/api/scan/start", {
        method: "POST",
        body: JSON.stringify({
          root_dir: rootDir,
          recursive,
          keep_per_group: keepN,
          similarity_threshold: state.similarityThreshold,
          time_window_sec: state.timeWindowSec,
          mode,
          max_group_size: state.maxGroupSize,
          weights: state.weights,
        }),
      });
      showWorkspace();
      switchTab("groups");
      startScanPolling();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function startScanPolling() {
    if (state.scanTimer) clearInterval(state.scanTimer);
    $("scanBanner").classList.remove("hidden");

    const poll = async () => {
      try {
        const s = await api("/api/scan/status");
        $("scanPhaseText").textContent = s.phase || "正在扫描...";
        $("scanCurrentFile").textContent = s.current_file || "";
        const total = s.total || 0;
        const processed = s.processed || 0;
        const pct = total > 0 ? Math.min(100, Math.round((processed / total) * 100)) : 5;
        $("scanProgressBar").style.width = `${pct}%`;
        $("scanCounts").textContent = `${processed} / ${total} 张 (${formatBytes(s.total_bytes || 0)})`;
        $("scanSpeed").textContent = s.speed_fps ? `${s.speed_fps} 张/秒` : "-";
        $("scanEta").textContent = s.eta_sec > 0 ? `剩余 ${s.eta_sec}s` : "";

        if (s.status !== "running") {
          clearInterval(state.scanTimer);
          state.scanTimer = null;
          $("scanBanner").classList.add("hidden");
          if (s.status === "completed") {
            toast(`扫描完成：共 ${total} 组照片单元`, "success");
          } else if (s.status === "cancelled") {
            toast("已停止扫描并保存当前进度", "warn");
          } else if (s.status === "error") {
            toast(`扫描出错: ${s.error}`, "error", 5000);
          }
          await refreshSummaryAndCurrentView();
        }
      } catch (_) {}
    };
    poll();
    state.scanTimer = setInterval(poll, 550);
  }

  async function refreshSummaryAndCurrentView() {
    const summary = await api("/api/project/summary");
    if (summary.loaded) applySummary(summary);
    if (state.activeTab === "groups") {
      await loadGroups(false);
    } else if (state.activeTab === "all") {
      await loadAllPhotos();
    } else if (state.activeTab === "retouch") {
      await loadRetouchPhotoList(false);
    } else if (state.activeTab === "staging") {
      await loadStagingStatus();
    }
  }

  // -------------------- Tab Switching --------------------

  function switchTab(tab, preferredPhotoId = null) {
    state.activeTab = tab;
    $("viewTabs").querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tab);
    });
    $("tabGroups").classList.toggle("hidden", tab !== "groups");
    $("tabAll").classList.toggle("hidden", tab !== "all");
    $("tabRetouch").classList.toggle("hidden", tab !== "retouch");
    $("tabStaging").classList.toggle("hidden", tab !== "staging");

    if (tab === "groups") loadGroups(false);
    else if (tab === "all") loadAllPhotos();
    else if (tab === "retouch") openRetouchStudio(preferredPhotoId);
    else if (tab === "staging") loadStagingStatus();
  }

  // -------------------- Group Navigator & Photo Grid --------------------

  async function loadGroups(autoPickFirst = false) {
    const data = await api(
      `/api/groups?filter=${state.groupFilter}&offset=${state.groupOffset}&limit=${state.groupLimit}`
    );
    state.groups = data.groups || [];
    state.groupTotal = data.total || 0;

    // Fallback gracefully to "all" if multi-groups is empty on initial load
    if (autoPickFirst && state.groups.length === 0 && state.groupFilter === "multi") {
      state.groupFilter = "all";
      syncFilterChip("groupFilterTabs", "all");
      return loadGroups(true);
    }

    renderGroupSidebar();

    if (state.groups.length > 0) {
      const stillExists = state.groups.some((g) => g.group_id === state.activeGroupId);
      if (autoPickFirst || !stillExists) {
        await selectGroup(state.groups[0].group_id);
      } else {
        await selectGroup(state.activeGroupId);
      }
    } else {
      state.activeGroupId = null;
      state.groupPhotos = [];
      $("currentGroupTitle").textContent = "暂无分组";
      $("currentGroupMeta").textContent = "";
      $("groupPhotoGrid").innerHTML = `<div class="empty-hint" style="padding:24px;">当前筛选条件下没有照片分组。</div>`;
      clearInspector();
    }
  }

  function renderGroupSidebar() {
    const listEl = $("groupList");
    if (!state.groups.length) {
      listEl.innerHTML = `<div class="empty-hint" style="padding:12px;">暂无匹配的分组</div>`;
    } else {
      listEl.innerHTML = state.groups
        .map((g, idx) => {
          const num = state.groupOffset + idx + 1;
          const active = g.group_id === state.activeGroupId ? "active" : "";
          const warnDot =
            g.has_blink_issue || g.has_blur_issue
              ? `<span class="dot-warn" title="组内含闭眼或糊片"></span>`
              : "";
          const revTick = g.reviewed ? `<span class="tick-reviewed" title="已复核">✓</span>` : "";
          return `
          <div class="group-item ${active}" data-gid="${g.group_id}">
            <img class="group-thumb" src="/api/photo/${g.cover_photo_id}/thumb" loading="lazy" alt="" />
            <div class="group-item-info">
              <div class="group-item-top">
                <span>第 ${num} 组 (${g.photo_count}张)</span>
                <span>${warnDot} ${revTick}</span>
              </div>
              <div class="group-item-sub">
                <span>留 ${g.kept_count} · 删 ${g.rejected_count}</span>
                <span>${formatTimeShort(g.start_ts)}</span>
              </div>
            </div>
          </div>`;
        })
        .join("");

      listEl.querySelectorAll(".group-item").forEach((el) => {
        el.onclick = () => selectGroup(Number(el.dataset.gid));
      });
    }

    const startIdx = state.groupTotal ? state.groupOffset + 1 : 0;
    const endIdx = Math.min(state.groupTotal, state.groupOffset + state.groups.length);
    $("groupPaginationInfo").textContent = `${startIdx}-${endIdx} / ${state.groupTotal} 组`;
    $("btnPrevGroupPage").disabled = state.groupOffset <= 0;
    $("btnNextGroupPage").disabled = state.groupOffset + state.groupLimit >= state.groupTotal;
  }

  async function selectGroup(groupId) {
    state.activeGroupId = groupId;
    renderGroupSidebar();
    const activeEl = $("groupList").querySelector(`.group-item.active`);
    if (activeEl) activeEl.scrollIntoView({ block: "nearest" });

    try {
      const data = await api(`/api/groups/${groupId}?sort=${state.groupSort}`);
      state.groupPhotos = data.photos || [];
      const grp = state.groups.find((g) => g.group_id === groupId);
      const grpIdx = state.groups.findIndex((g) => g.group_id === groupId);
      const dispNum = grpIdx >= 0 ? state.groupOffset + grpIdx + 1 : groupId;
      $("currentGroupTitle").textContent = `第 ${dispNum} 组`;
      if (grp) {
        $("currentGroupMeta").textContent =
          `共 ${grp.photo_count} 张 · 保留 ${grp.kept_count} 张 · 淘汰 ${grp.rejected_count} 张 · 可释放 ${formatBytes(grp.reclaim_bytes)} · ${formatDateTime(grp.start_ts)}`;
      }
      renderGroupPhotos();

      if (state.groupPhotos.length > 0) {
        const keepSelected = state.groupPhotos.some((p) => p.id === state.selectedPhotoId);
        selectPhoto(keepSelected ? state.selectedPhotoId : state.groupPhotos[0].id);
      } else {
        clearInspector();
      }
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function getFilteredGroupPhotos() {
    if (state.inGroupFilter === "keep") {
      return state.groupPhotos.filter((p) => p.decision === "keep");
    }
    if (state.inGroupFilter === "reject") {
      return state.groupPhotos.filter((p) => p.decision === "reject");
    }
    if (state.inGroupFilter === "weighted") {
      return state.groupPhotos.filter((p) => Math.abs(Number(p.manual_weight || 0)) > 0.5);
    }
    return state.groupPhotos;
  }

  let _autoCollapsedLeft = false;
  function setCenterViewMode(mode) {
    state.centerViewMode = mode === "loupe" ? "loupe" : "grid";
    syncSegActive("segCenterView", state.centerViewMode);
    $("groupPhotoGrid").classList.toggle("hidden", state.centerViewMode !== "grid");
    $("groupLoupeView").classList.toggle("hidden", state.centerViewMode !== "loupe");
    $("cardSizeWrap").classList.toggle("hidden", state.centerViewMode !== "grid");
    if (state.centerViewMode === "loupe") {
      if (window.innerWidth < 1180 && !state.hideLeft) {
        state.hideLeft = true;
        _autoCollapsedLeft = true;
        applyWorkspacePanels();
      }
      state.loupeZoom = 1;
      state.loupePanX = 0;
      state.loupePanY = 0;
      renderLoupe();
    } else {
      if (_autoCollapsedLeft) {
        state.hideLeft = false;
        _autoCollapsedLeft = false;
        applyWorkspacePanels();
      }
      renderGroupPhotos();
    }
  }

  function applyWorkspacePanels() {
    const ws = $("tabGroups");
    ws.classList.toggle("hide-left", state.hideLeft);
    ws.classList.toggle("hide-right", state.hideRight);
    $("btnToggleLeft").textContent = state.hideLeft ? "◧ 展开列表" : "◧ 列表";
    $("btnToggleRight").textContent = state.hideRight ? "展开详情 ◨" : "详情 ◨";
  }

  function renderGroupPhotos() {
    const grid = $("groupPhotoGrid");
    const list = getFilteredGroupPhotos();
    if (!list.length) {
      grid.innerHTML = `<div class="empty-hint" style="padding:24px;grid-column:1/-1;">当前组内筛选条件下没有照片（可点击「全部」查看）。</div>`;
      if (state.centerViewMode === "loupe") renderLoupe();
      return;
    }

    grid.innerHTML = list
      .map((p) => {
        const isKeep = p.decision === "keep";
        const isSel = p.id === state.selectedPhotoId;
        const rankLabel = p.ai_rank <= state.keepPerGroup ? `#${p.ai_rank} 推荐` : `#${p.ai_rank}`;
        const rankCls = p.ai_rank <= state.keepPerGroup ? "top-pick" : "";
        const lockIcon = p.user_locked ? "🔒 " : "";
        const tagsHtml = (p.tags || [])
          .slice(0, 4)
          .map((t) => `<span class="tag-chip ${tagClass(t)}">${escapeHtml(t)}</span>`)
          .join("");

        return `
        <div class="photo-card state-${p.decision} ${isSel ? "selected" : ""}" data-pid="${p.id}">
          <div class="card-media">
            <img src="/api/photo/${p.id}/thumb" loading="lazy" alt="${escapeHtml(p.stem)}" />
            <span class="badge-rank ${rankCls}">${rankLabel}</span>
            <span class="badge-decision ${p.decision}">${lockIcon}${isKeep ? "保留" : "淘汰"}</span>
            <span class="badge-format">${escapeHtml(p.format_label)}</span>
            <span class="badge-score">${Math.round(p.ai_score)}分</span>
          </div>
          <div class="card-body">
            <div class="card-title-row">
              <span class="card-filename" title="${escapeHtml(p.primary_rel_path)}">${escapeHtml(p.stem)}</span>
              <span class="card-size">${formatBytes(p.file_size)}</span>
            </div>
            <div class="tags-wrap">${tagsHtml}</div>
            <div class="card-actions">
              <button class="card-btn ${isKeep ? "active-keep" : ""}" data-act="keep" data-pid="${p.id}">保留 [P]</button>
              <button class="card-btn ${!isKeep ? "active-reject" : ""}" data-act="reject" data-pid="${p.id}">淘汰 [X]</button>
            </div>
          </div>
        </div>`;
      })
      .join("");

    grid.querySelectorAll(".photo-card").forEach((card) => {
      const pid = Number(card.dataset.pid);
      card.onclick = (e) => {
        const btn = e.target.closest("button[data-act]");
        if (btn) {
          e.stopPropagation();
          setPhotoDecision([pid], btn.dataset.act);
          return;
        }
        selectPhoto(pid);
      };
      card.ondblclick = () => {
        selectPhoto(pid);
        openLightbox();
      };
    });

    if (state.centerViewMode === "loupe") renderLoupe();
  }

  function applyLoupeTransform() {
    const img = $("loupeImg");
    const stage = $("loupeStage");
    if (!img || !stage) return;
    img.style.transform = `translate(${state.loupePanX}px, ${state.loupePanY}px) scale(${state.loupeZoom})`;
    stage.classList.toggle("zoomed", state.loupeZoom > 1);
    $("loupeZoomHint").textContent =
      state.loupeZoom === 1 ? "点击/滚轮放大" : `${Math.round(state.loupeZoom * 100)}% (拖拽平移)`;
  }

  function renderLoupe() {
    const list = getFilteredGroupPhotos();
    const strip = $("loupeFilmstrip");
    if (!list.length) {
      $("loupeImg").src = "";
      $("loupeFilename").textContent = "暂无照片";
      $("loupeScoreInfo").textContent = "";
      strip.innerHTML = "";
      return;
    }
    const photo = list.find((p) => p.id === state.selectedPhotoId) || list[0];
    if (photo.id !== state.selectedPhotoId) {
      state.selectedPhotoId = photo.id;
      renderInspector(photo);
    }

    const mw = Number(photo.manual_weight || 0);
    const mwTxt = mw > 0 ? ` · 人工 +${Math.round(mw)}` : mw < 0 ? ` · 人工 ${Math.round(mw)}` : "";
    $("loupeFilename").textContent = photo.primary_rel_path;
    $("loupeScoreInfo").textContent = `#${photo.ai_rank} · AI ${Math.round(photo.ai_score)}分${mwTxt} · ${photo.format_label}`;
    const decBadge = $("loupeDecisionBadge");
    decBadge.textContent = `${photo.user_locked ? "🔒 " : ""}${photo.decision === "keep" ? "保留" : "淘汰"}`;
    decBadge.className = `badge-decision ${photo.decision}`;

    const targetSrc = `/api/photo/${photo.id}/preview?size=full`;
    if ($("loupeImg").getAttribute("data-src") !== targetSrc) {
      $("loupeImg").setAttribute("data-src", targetSrc);
      $("loupeImg").src = targetSrc;
    }
    applyLoupeTransform();

    strip.innerHTML = list
      .map(
        (p) => `
      <div class="loupe-film-item ${p.decision} ${p.id === photo.id ? "active" : ""}" data-pid="${p.id}">
        <img src="/api/photo/${p.id}/thumb" loading="lazy" alt="" />
        <span class="loupe-film-rank">#${p.ai_rank}</span>
      </div>`
      )
      .join("");

    strip.querySelectorAll(".loupe-film-item").forEach((el) => {
      el.onclick = () => {
        state.loupeZoom = 1;
        state.loupePanX = 0;
        state.loupePanY = 0;
        selectPhoto(Number(el.dataset.pid));
      };
    });

    const activeFilm = strip.querySelector(".loupe-film-item.active");
    if (activeFilm) activeFilm.scrollIntoView({ block: "nearest", inline: "center" });
  }

  function selectPhoto(photoId) {
    state.selectedPhotoId = photoId;
    document.querySelectorAll(".photo-card").forEach((c) => {
      const isMatch = Number(c.dataset.pid) === photoId;
      c.classList.toggle("selected", isMatch);
      if (isMatch) c.scrollIntoView({ block: "nearest" });
    });
    const photo =
      state.groupPhotos.find((p) => p.id === photoId) ||
      state.allPhotos.find((p) => p.id === photoId);
    if (photo) renderInspector(photo);
    if (state.centerViewMode === "loupe" && state.activeTab === "groups") {
      renderLoupe();
    }
  }

  function clearInspector() {
    state.selectedPhotoId = null;
    $("inspectorEmpty").classList.remove("hidden");
    $("inspectorContent").classList.add("hidden");
  }

  function renderInspector(photo) {
    $("inspectorEmpty").classList.add("hidden");
    $("inspectorContent").classList.remove("hidden");
    $("inspFilename").textContent = photo.primary_rel_path;
    $("inspSub").textContent = `${photo.format_label} · ${formatBytes(photo.file_size)} · ${photo.width}×${photo.height}`;
    $("inspTotalScore").textContent = Math.round(photo.ai_score);

    const mw = Math.round(Number(photo.manual_weight || 0));
    $("inspWeightReadout").textContent = mw > 0 ? `+${mw} 分` : `${mw} 分`;
    $("inspWeightControls")
      .querySelectorAll(".weight-btn")
      .forEach((b) => {
        const abs = b.dataset.abs;
        b.classList.toggle("active", abs !== undefined && Number(abs) === mw && mw !== 0);
      });

    // Face crops
    const faceGrid = $("inspFaceCrops");
    const faces = photo.faces || [];
    if (!faces.length) {
      faceGrid.innerHTML = `<div class="empty-hint" style="grid-column:1/-1;">未检测到人脸（按画面主体清晰度评分）</div>`;
    } else {
      faceGrid.innerHTML = faces
        .slice(0, 6)
        .map((f, i) => {
          const blinkTxt =
            f.blink_status === "closed"
              ? "闭眼"
              : f.blink_status === "half"
              ? "半睁"
              : "睁眼";
          const blinkColor =
            f.blink_status === "closed"
              ? "color:var(--reject)"
              : f.blink_status === "half"
              ? "color:var(--gold)"
              : "color:var(--keep)";
          return `
          <div class="face-crop-card">
            <img src="/api/photo/${photo.id}/face/${i}" loading="lazy" alt="Face ${i + 1}" />
            <div class="face-crop-meta">
              <span style="${blinkColor};font-weight:600">${blinkTxt}</span>
              <span>锐度 ${Math.round(f.sharpness)}</span>
            </div>
          </div>`;
        })
        .join("");
    }

    // Score bars
    const eyeOpenPct =
      photo.blink_status === "open"
        ? 98
        : photo.blink_status === "half"
        ? 55
        : photo.blink_status === "closed"
        ? 12
        : null;
    const bars = [
      { label: "焦点锐度", val: Math.round(photo.group_sharpness || 0), color: "#3b82f6" },
      ...(eyeOpenPct !== null
        ? [{ label: "睁眼状态", val: eyeOpenPct, color: eyeOpenPct >= 80 ? "#22c55e" : "#ef4444" }]
        : []),
      ...(photo.primary_face_count > 0
        ? [{ label: "表情微笑", val: Math.round(55 + (photo.smile_score || 0) * 45), color: "#f59e0b" }]
        : []),
      { label: "曝光均衡", val: Math.round(photo.exposure_score || 0), color: "#10b981" },
    ];

    $("inspScoreBars").innerHTML = bars
      .map(
        (b) => `
      <div class="score-row">
        <span>${b.label}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, b.val)}%;background:${b.color}"></div></div>
        <span>${b.val}</span>
      </div>`
      )
      .join("");

    $("inspTags").innerHTML = (photo.tags || [])
      .map((t) => `<span class="tag-chip ${tagClass(t)}">${escapeHtml(t)}</span>`)
      .join("");

    const ex = photo.exif || {};
    $("inspExifTable").innerHTML = `
      <div class="exif-kv"><span>拍摄时间</span>${escapeHtml(ex.datetime || formatDateTime(photo.capture_ts))}</div>
      <div class="exif-kv"><span>曝光参数</span>${escapeHtml([ex.shutter, ex.aperture, ex.iso].filter(Boolean).join(" · ") || "-")}</div>
      <div class="exif-kv"><span>焦距 / 镜头</span>${escapeHtml([ex.focal_length, ex.lens].filter(Boolean).join(" ") || "-")}</div>
      <div class="exif-kv"><span>相机型号</span>${escapeHtml(ex.camera || "-")}</div>
    `;

    $("inspAssocFiles").textContent =
      "联动文件: " + (photo.associated_files || []).join("  |  ");
  }

  // -------------------- Decisions & Undo --------------------

  async function setPhotoDecision(photoIds, decision, recordUndo = true) {
    if (!photoIds || !photoIds.length) return;
    if (recordUndo) {
      const prevList = photoIds
        .map((id) => {
          const p =
            state.groupPhotos.find((x) => x.id === id) ||
            state.allPhotos.find((x) => x.id === id);
          return p ? { id, decision: p.decision } : null;
        })
        .filter(Boolean);
      if (prevList.length) state.undoStack.push(prevList);
      if (state.undoStack.length > 50) state.undoStack.shift();
    }

    try {
      const res = await api("/api/photo/decision", {
        method: "POST",
        body: JSON.stringify({ photo_ids: photoIds, decision, lock: true }),
      });
      if (res.summary) applySummary(res.summary);

      // Update local arrays smoothly
      const idSet = new Set(photoIds);
      for (const p of state.groupPhotos) {
        if (idSet.has(p.id)) {
          p.decision = decision;
          p.user_locked = 1;
        }
      }
      for (const p of state.allPhotos) {
        if (idSet.has(p.id)) {
          p.decision = decision;
          p.user_locked = 1;
        }
      }

      if (state.activeTab === "groups") {
        // Update group counts in sidebar cache
        const grp = state.groups.find((g) => g.group_id === state.activeGroupId);
        if (grp) {
          grp.kept_count = state.groupPhotos.filter((p) => p.decision === "keep").length;
          grp.rejected_count = state.groupPhotos.filter((p) => p.decision === "reject").length;
          grp.reclaim_bytes = state.groupPhotos
            .filter((p) => p.decision === "reject")
            .reduce((acc, p) => acc + p.file_size, 0);
          $("currentGroupMeta").textContent =
            `共 ${grp.photo_count} 张 · 保留 ${grp.kept_count} 张 · 淘汰 ${grp.rejected_count} 张 · 可释放 ${formatBytes(grp.reclaim_bytes)} · ${formatDateTime(grp.start_ts)}`;
        }
        renderGroupSidebar();
        renderGroupPhotos();
      } else if (state.activeTab === "all") {
        renderAllPhotosGrid();
      }

      if (state.lbOpen) updateLightboxState();
      if (state.cmpOpen) renderCompareGrid();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function undoLastDecision() {
    const last = state.undoStack.pop();
    if (!last || !last.length) {
      toast("没有可撤销的保留/淘汰操作", "warn");
      return;
    }
    const keeps = last.filter((x) => x.decision === "keep").map((x) => x.id);
    const rejects = last.filter((x) => x.decision === "reject").map((x) => x.id);
    if (keeps.length) await setPhotoDecision(keeps, "keep", false);
    if (rejects.length) await setPhotoDecision(rejects, "reject", false);
    toast("已撤销上一步操作", "info", 1800);
  }

  // -------------------- All Photos Tab --------------------

  async function loadAllPhotos() {
    const data = await api(
      `/api/photos?filter=${state.allFilter}&sort=${state.allSort}&offset=${state.allOffset}&limit=${state.allLimit}`
    );
    state.allPhotos = data.photos || [];
    state.allTotal = data.total || 0;
    renderAllPhotosGrid();
  }

  function renderAllPhotosGrid() {
    const grid = $("allPhotoGrid");
    const totalPages = Math.max(1, Math.ceil(state.allTotal / state.allLimit));
    const curPage = Math.floor(state.allOffset / state.allLimit) + 1;
    $("allTotalLabel").textContent = `共 ${state.allTotal} 张`;
    $("allPageLabel").textContent = `${curPage} / ${totalPages}`;
    $("btnAllPrevPage").disabled = state.allOffset <= 0;
    $("btnAllNextPage").disabled = state.allOffset + state.allLimit >= state.allTotal;

    if (!state.allPhotos.length) {
      grid.innerHTML = `<div class="empty-hint" style="padding:24px;">当前筛选下暂无照片。</div>`;
      return;
    }

    grid.innerHTML = state.allPhotos
      .map((p) => {
        const isKeep = p.decision === "keep";
        const tagsHtml = (p.tags || [])
          .slice(0, 3)
          .map((t) => `<span class="tag-chip ${tagClass(t)}">${escapeHtml(t)}</span>`)
          .join("");
        return `
        <div class="photo-card state-${p.decision}" data-pid="${p.id}">
          <div class="card-media">
            <img src="/api/photo/${p.id}/thumb" loading="lazy" alt="${escapeHtml(p.stem)}" />
            <span class="badge-decision ${p.decision}">${isKeep ? "保留" : "淘汰"}</span>
            <span class="badge-format">${escapeHtml(p.format_label)}</span>
            <span class="badge-score">${Math.round(p.ai_score)}分</span>
          </div>
          <div class="card-body">
            <div class="card-title-row">
              <span class="card-filename" title="${escapeHtml(p.primary_rel_path)}">${escapeHtml(p.stem)}</span>
              <span class="card-size">${formatBytes(p.file_size)}</span>
            </div>
            <div class="tags-wrap">${tagsHtml}</div>
            <div class="card-actions">
              <button class="card-btn ${isKeep ? "active-keep" : ""}" data-act="keep" data-pid="${p.id}">保留</button>
              <button class="card-btn ${!isKeep ? "active-reject" : ""}" data-act="reject" data-pid="${p.id}">淘汰</button>
            </div>
          </div>
        </div>`;
      })
      .join("");

    grid.querySelectorAll(".photo-card").forEach((card) => {
      const pid = Number(card.dataset.pid);
      card.onclick = (e) => {
        const btn = e.target.closest("button[data-act]");
        if (btn) {
          e.stopPropagation();
          setPhotoDecision([pid], btn.dataset.act);
          return;
        }
        state.selectedPhotoId = pid;
        openLightbox(state.allPhotos);
      };
    });
  }

  // -------------------- Staging (_待删除) Tab --------------------

  async function loadStagingStatus() {
    const stg = await api("/api/staging/status");
    $("stgPhotoCount").textContent = `${stg.staged_photos} 张`;
    $("stgFileCount").textContent = `${stg.staged_files} 个`;
    $("stgBytes").textContent = formatBytes(stg.staged_bytes);
    $("stagingTabBadge").textContent = stg.staged_photos;

    const hasStaged = stg.staged_photos > 0;
    $("btnRestoreAllStaged").disabled = !hasStaged;
    $("btnPurgeRecycle").disabled = !hasStaged;
    $("btnPurgePermanent").disabled = !hasStaged;

    const opsEl = $("opsList");
    const ops = stg.operations || [];
    if (!ops.length) {
      opsEl.innerHTML = `<div class="empty-hint">暂无移入记录。淘汰后的照片可通过顶部「将淘汰移入 _待删除」先安全隔离在此。</div>`;
      return;
    }

    opsEl.innerHTML = ops
      .map((op) => {
        const canRestore = op.op_type === "stage_move" && !op.reverted && hasStaged;
        return `
        <div class="op-row">
          <div>
            <strong>${op.op_type === "stage_move" ? "移入 _待删除" : op.op_type}</strong>
            <span class="muted-text" style="margin-left:10px">${formatDateTime(op.created_at)}</span>
            <div class="muted-text">涉及 ${op.photo_count} 组照片（${op.file_count} 个物理文件，共 ${formatBytes(op.total_bytes)}）</div>
          </div>
          <div>
            ${
              canRestore
                ? `<button class="btn btn-xs btn-secondary" data-restore-batch="${escapeHtml(op.batch_id)}">还原此批次</button>`
                : `<span class="muted-text">${op.reverted ? "已还原/已清理" : "已完成"}</span>`
            }
          </div>
        </div>`;
      })
      .join("");

    opsEl.querySelectorAll("button[data-restore-batch]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          const res = await api("/api/staging/restore", {
            method: "POST",
            body: JSON.stringify({ batch_id: btn.dataset.restoreBatch }),
          });
          toast(`已还原 ${res.restored_photos} 组照片（${res.restored_files} 个文件）`, "success");
          if (res.summary) applySummary(res.summary);
          await loadStagingStatus();
        } catch (err) {
          toast(err.message, "error");
        }
      };
    });
  }

  // -------------------- Lightbox & Side-by-Side Compare --------------------

  function getActivePhotoList() {
    if (state.activeTab === "all" && state.allPhotos.length) return state.allPhotos;
    if (state.activeTab === "groups" && state.groupPhotos.length) {
      return getFilteredGroupPhotos();
    }
    return state.groupPhotos;
  }

  async function applyPhotoManualWeight(photoId, deltaOrVal, isAbsolute = false) {
    const photo = state.groupPhotos.find((p) => p.id === photoId);
    if (!photo) return;
    const cur = Number(photo.manual_weight || 0);
    const nextW = isAbsolute
      ? Number(deltaOrVal)
      : Math.max(-50, Math.min(50, cur + Number(deltaOrVal)));
    try {
      const res = await api("/api/photo/weight", {
        method: "POST",
        body: JSON.stringify({
          photo_id: photoId,
          manual_weight: nextW,
          auto_decision: true,
        }),
      });
      if (res.summary) applySummary(res.summary);
      if (res.photos) {
        state.groupPhotos = res.photos;
        const grp = state.groups.find((g) => g.group_id === state.activeGroupId);
        if (grp) {
          grp.kept_count = state.groupPhotos.filter((p) => p.decision === "keep").length;
          grp.rejected_count = state.groupPhotos.filter((p) => p.decision === "reject").length;
          grp.reclaim_bytes = state.groupPhotos
            .filter((p) => p.decision === "reject")
            .reduce((acc, p) => acc + p.file_size, 0);
          $("currentGroupMeta").textContent =
            `共 ${grp.photo_count} 张 · 保留 ${grp.kept_count} 张 · 淘汰 ${grp.rejected_count} 张 · 可释放 ${formatBytes(grp.reclaim_bytes)} · ${formatDateTime(grp.start_ts)}`;
        }
        renderGroupSidebar();
        renderGroupPhotos();
        selectPhoto(photoId);
      }
      toast(
        nextW === 0
          ? "已重置该照片的人工权重"
          : `人工权重已设为 ${nextW > 0 ? "+" + nextW : nextW} 分`,
        "info",
        1800
      );
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function openLightbox(customList = null) {
    const list = Array.isArray(customList) ? customList : getActivePhotoList();
    if (!list.length) return;
    if (!state.selectedPhotoId || !list.some((p) => p.id === state.selectedPhotoId)) {
      state.selectedPhotoId = list[0].id;
    }
    state.lbOpen = true;
    state.lbZoom = 1;
    state.lbPanX = 0;
    state.lbPanY = 0;
    $("lightboxModal").classList.remove("hidden");
    updateLightboxState(list);
  }

  function closeLightbox() {
    state.lbOpen = false;
    $("lightboxModal").classList.add("hidden");
  }

  function updateLightboxState(listOverride = null) {
    const list = Array.isArray(listOverride) ? listOverride : getActivePhotoList();
    const photo = list.find((p) => p.id === state.selectedPhotoId) || list[0];
    if (!photo) return;
    state.selectedPhotoId = photo.id;

    $("lbFilename").textContent = photo.primary_rel_path;
    $("lbMeta").textContent =
      `AI ${Math.round(photo.ai_score)}分 · ${photo.decision === "keep" ? "✓ 已保留" : "✕ 已淘汰"} · ${photo.format_label} · ${formatBytes(photo.file_size)}`;
    $("lbImage").src = `/api/photo/${photo.id}/preview?size=full`;
    applyLightboxTransform();

    const faceStrip = $("lbFaceStrip");
    const faces = photo.faces || [];
    if (faces.length) {
      faceStrip.classList.remove("hidden");
      faceStrip.innerHTML = faces
        .slice(0, 4)
        .map((_, i) => `<img src="/api/photo/${photo.id}/face/${i}" alt="" />`)
        .join("");
    } else {
      faceStrip.classList.add("hidden");
      faceStrip.innerHTML = "";
    }

    $("lbFilmstrip").innerHTML = list
      .slice(0, 40)
      .map(
        (p) => `
      <div class="film-item ${p.decision} ${p.id === photo.id ? "active" : ""}" data-pid="${p.id}">
        <img src="/api/photo/${p.id}/thumb" alt="" />
      </div>`
      )
      .join("");
    $("lbFilmstrip")
      .querySelectorAll(".film-item")
      .forEach((el) => {
        el.onclick = () => {
          state.selectedPhotoId = Number(el.dataset.pid);
          state.lbZoom = 1;
          state.lbPanX = 0;
          state.lbPanY = 0;
          updateLightboxState(list);
        };
      });
  }

  function applyLightboxTransform() {
    const img = $("lbImage");
    const stage = $("lbStage");
    img.style.transform = `translate(${state.lbPanX}px, ${state.lbPanY}px) scale(${state.lbZoom})`;
    stage.classList.toggle("zoomed", state.lbZoom > 1);
    $("lbZoomBtn").textContent =
      state.lbZoom === 1 ? "缩放: 适应屏幕 (点击图片放大)" : `缩放: ${Math.round(state.lbZoom * 100)}%`;
  }

  function openCompare() {
    const list = state.groupPhotos;
    if (!list.length) return;
    state.cmpPhotos = list.slice(0, Math.min(3, list.length));
    state.cmpOpen = true;
    state.cmpZoom = 1;
    state.cmpPanX = 0;
    state.cmpPanY = 0;
    $("compareModal").classList.remove("hidden");
    renderCompareGrid();
  }

  function closeCompare() {
    state.cmpOpen = false;
    $("compareModal").classList.add("hidden");
  }

  function renderCompareGrid() {
    const grid = $("compareGrid");
    grid.innerHTML = state.cmpPhotos
      .map((p) => {
        const latest = state.groupPhotos.find((x) => x.id === p.id) || p;
        const isKeep = latest.decision === "keep";
        return `
        <div class="compare-pane">
          <div class="compare-pane-head">
            <span><strong>#${latest.ai_rank}</strong> ${escapeHtml(latest.stem)} (${Math.round(latest.ai_score)}分)</span>
            <div style="display:flex;gap:5px">
              <button class="btn btn-xs ${isKeep ? "btn-keep" : "btn-secondary"}" data-cmp-act="keep" data-pid="${latest.id}">保留</button>
              <button class="btn btn-xs ${!isKeep ? "btn-reject" : "btn-secondary"}" data-cmp-act="reject" data-pid="${latest.id}">淘汰</button>
            </div>
          </div>
          <div class="compare-viewport">
            <img src="/api/photo/${latest.id}/preview?size=full" draggable="false" alt="" />
          </div>
        </div>`;
      })
      .join("");

    applyCompareTransform();

    grid.querySelectorAll("button[data-cmp-act]").forEach((btn) => {
      btn.onclick = () => setPhotoDecision([Number(btn.dataset.pid)], btn.dataset.cmpAct);
    });

    grid.querySelectorAll(".compare-viewport").forEach((vp) => {
      vp.onwheel = (e) => {
        e.preventDefault();
        const delta = e.deltaY < 0 ? 0.35 : -0.35;
        state.cmpZoom = Math.max(1, Math.min(4, state.cmpZoom + delta));
        if (state.cmpZoom === 1) {
          state.cmpPanX = 0;
          state.cmpPanY = 0;
        }
        applyCompareTransform();
      };
      vp.onmousedown = (e) => {
        if (state.cmpZoom <= 1) return;
        state.cmpDragging = true;
        state.cmpDragStartX = e.clientX - state.cmpPanX;
        state.cmpDragStartY = e.clientY - state.cmpPanY;
      };
    });
  }

  function applyCompareTransform() {
    $("compareGrid")
      .querySelectorAll(".compare-viewport img")
      .forEach((img) => {
        img.style.transform = `translate(${state.cmpPanX}px, ${state.cmpPanY}px) scale(${state.cmpZoom})`;
      });
  }

  // -------------------- Event Bindings --------------------

  function syncFilterChip(containerId, val) {
    $(containerId)
      .querySelectorAll(".filter-chip")
      .forEach((c) => c.classList.toggle("active", c.dataset.filter === val));
  }

  function bindEvents() {
    $("btnHome").onclick = showWelcome;
    $("btnSwitchFolder").onclick = showWelcome;

    $("btnBrowseFolder").onclick = async () => {
      try {
        const res = await api("/api/pick-folder", {
          method: "POST",
          body: JSON.stringify({ initial_dir: $("inputFolderPath").value.trim() || null }),
        });
        if (res.path) $("inputFolderPath").value = res.path;
      } catch (err) {
        toast(err.message, "error");
      }
    };

    $("btnStartScan").onclick = () => triggerScan($("inputFolderPath").value);
    $("btnCancelScan").onclick = async () => {
      try {
        await api("/api/scan/cancel", { method: "POST" });
      } catch (err) {
        toast(err.message, "error");
      }
    };

    // Topbar segmented controls
    $("segKeepN").onclick = (e) => {
      const btn = e.target.closest("button[data-val]");
      if (!btn) return;
      state.keepPerGroup = Number(btn.dataset.val);
      syncSegActive("segKeepN", btn.dataset.val);
    };
    $("segCluster").onclick = (e) => {
      const btn = e.target.closest("button[data-val]");
      if (!btn) return;
      state.similarityThreshold = Number(btn.dataset.val);
      syncSegActive("segCluster", btn.dataset.val);
    };
    $("segMode").onclick = (e) => {
      const btn = e.target.closest("button[data-val]");
      if (!btn) return;
      state.clusterMode = btn.dataset.val;
      syncSegActive("segMode", btn.dataset.val);
    };

    $("btnApplyRegroup").onclick = async () => {
      try {
        const res = await api("/api/regroup", {
          method: "POST",
          body: JSON.stringify({
            keep_per_group: state.keepPerGroup,
            similarity_threshold: state.similarityThreshold,
            time_window_sec: state.timeWindowSec,
            mode: state.clusterMode,
            max_group_size: state.maxGroupSize,
            weights: state.weights,
            reset_locks: false,
          }),
        });
        if (res.summary) applySummary(res.summary);
        state.groupOffset = 0;
        await loadGroups(true);
        toast("已完成智能重新分组", "success");
      } catch (err) {
        toast(err.message, "error");
      }
    };

    // AI Weights & Group Cap Modal
    const syncWeightModalUI = () => {
      $("wFocus").value = Math.round(state.weights.focus ?? 42);
      $("wEye").value = Math.round(state.weights.eye ?? 32);
      $("wSmile").value = Math.round(state.weights.smile ?? 14);
      $("wExposure").value = Math.round(state.weights.exposure ?? 12);
      $("wFocusVal").textContent = `${$("wFocus").value}%`;
      $("wEyeVal").textContent = `${$("wEye").value}%`;
      $("wSmileVal").textContent = `${$("wSmile").value}%`;
      $("wExposureVal").textContent = `${$("wExposure").value}%`;
      $("selMaxGroupSize").value = String(state.maxGroupSize);
      $("selTimeWindow").value = String(state.timeWindowSec);
    };
    $("btnOpenWeights").onclick = () => {
      syncWeightModalUI();
      $("weightsModal").classList.remove("hidden");
    };
    $("weightsCloseBtn").onclick = () => $("weightsModal").classList.add("hidden");
    $("weightsCancelBtn").onclick = () => $("weightsModal").classList.add("hidden");
    $("weightsModal").onclick = (e) => {
      if (e.target === $("weightsModal")) $("weightsModal").classList.add("hidden");
    };
    for (const [id, valId] of [
      ["wFocus", "wFocusVal"],
      ["wEye", "wEyeVal"],
      ["wSmile", "wSmileVal"],
      ["wExposure", "wExposureVal"],
    ]) {
      $(id).oninput = () => {
        $(valId).textContent = `${$(id).value}%`;
      };
    }
    const PRESETS = {
      balanced: { focus: 42, eye: 32, smile: 14, exposure: 12 },
      focus: { focus: 65, eye: 20, smile: 5, exposure: 10 },
      expression: { focus: 28, eye: 36, smile: 28, exposure: 8 },
      scenic: { focus: 75, eye: 0, smile: 0, exposure: 25 },
    };
    $("weightPresets").onclick = (e) => {
      const btn = e.target.closest("button[data-preset]");
      if (!btn) return;
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
      $("wFocus").value = p.focus;
      $("wEye").value = p.eye;
      $("wSmile").value = p.smile;
      $("wExposure").value = p.exposure;
      $("wFocusVal").textContent = `${p.focus}%`;
      $("wEyeVal").textContent = `${p.eye}%`;
      $("wSmileVal").textContent = `${p.smile}%`;
      $("wExposureVal").textContent = `${p.exposure}%`;
    };
    $("btnApplyWeights").onclick = async () => {
      const newWeights = {
        focus: Number($("wFocus").value),
        eye: Number($("wEye").value),
        smile: Number($("wSmile").value),
        exposure: Number($("wExposure").value),
      };
      state.weights = newWeights;
      state.maxGroupSize = Number($("selMaxGroupSize").value);
      state.timeWindowSec = Number($("selTimeWindow").value);
      $("weightsModal").classList.add("hidden");
      try {
        const res = await api("/api/regroup", {
          method: "POST",
          body: JSON.stringify({
            keep_per_group: state.keepPerGroup,
            similarity_threshold: state.similarityThreshold,
            time_window_sec: state.timeWindowSec,
            mode: state.clusterMode,
            max_group_size: state.maxGroupSize,
            weights: state.weights,
            reset_locks: false,
          }),
        });
        if (res.summary) applySummary(res.summary);
        state.groupOffset = 0;
        await loadGroups(true);
        toast("已按新权重与分组上限完成重算", "success");
      } catch (err) {
        toast(err.message, "error");
      }
    };

    $("viewTabs").onclick = (e) => {
      const btn = e.target.closest(".tab-btn[data-tab]");
      if (btn) switchTab(btn.dataset.tab);
    };

    // Group filter & pagination
    $("groupFilterTabs").onclick = (e) => {
      const btn = e.target.closest(".filter-chip[data-filter]");
      if (!btn) return;
      state.groupFilter = btn.dataset.filter;
      state.groupOffset = 0;
      syncFilterChip("groupFilterTabs", state.groupFilter);
      loadGroups(true);
    };
    $("btnPrevGroupPage").onclick = () => {
      state.groupOffset = Math.max(0, state.groupOffset - state.groupLimit);
      loadGroups(true);
    };
    $("btnNextGroupPage").onclick = () => {
      state.groupOffset += state.groupLimit;
      loadGroups(true);
    };

    $("segGroupSort").onclick = (e) => {
      const btn = e.target.closest("button[data-val]");
      if (!btn) return;
      state.groupSort = btn.dataset.val;
      syncSegActive("segGroupSort", state.groupSort);
      if (state.activeGroupId !== null) selectGroup(state.activeGroupId);
    };

    // Center view mode, card size, in-group filter, collapsible sidebars
    $("segCenterView").onclick = (e) => {
      const btn = e.target.closest("button[data-val]");
      if (!btn) return;
      setCenterViewMode(btn.dataset.val);
    };
    $("cardSizeSlider").oninput = () => {
      $("groupPhotoGrid").style.setProperty("--card-min", `${$("cardSizeSlider").value}px`);
    };
    $("segGroupFilter").onclick = (e) => {
      const btn = e.target.closest("button[data-val]");
      if (!btn) return;
      state.inGroupFilter = btn.dataset.val;
      syncSegActive("segGroupFilter", state.inGroupFilter);
      renderGroupPhotos();
    };
    $("btnToggleLeft").onclick = () => {
      state.hideLeft = !state.hideLeft;
      applyWorkspacePanels();
    };
    $("btnToggleRight").onclick = () => {
      state.hideRight = !state.hideRight;
      applyWorkspacePanels();
    };

    // In-workspace Loupe interactions
    $("loupePrevBtn").onclick = () => movePhotoStep(-1);
    $("loupeNextBtn").onclick = () => movePhotoStep(1);
    $("loupeKeepBtn").onclick = () => {
      if (state.selectedPhotoId) setPhotoDecision([state.selectedPhotoId], "keep");
    };
    $("loupeRejectBtn").onclick = () => {
      if (state.selectedPhotoId) setPhotoDecision([state.selectedPhotoId], "reject");
    };
    $("loupeBoostBtn").onclick = () => {
      if (state.selectedPhotoId) applyPhotoManualWeight(state.selectedPhotoId, 15, false);
    };
    $("loupePenalizeBtn").onclick = () => {
      if (state.selectedPhotoId) applyPhotoManualWeight(state.selectedPhotoId, -15, false);
    };
    $("loupeResetWeightBtn").onclick = () => {
      if (state.selectedPhotoId) applyPhotoManualWeight(state.selectedPhotoId, 0, true);
    };
    let loupeMoved = false;
    $("loupeStage").onmousedown = (e) => {
      if (e.target.closest(".loupe-floating-bar, .loupe-top-pill") || state.loupeZoom <= 1) return;
      state.loupeDragging = true;
      loupeMoved = false;
      state.loupeDragStartX = e.clientX - state.loupePanX;
      state.loupeDragStartY = e.clientY - state.loupePanY;
    };
    $("loupeStage").onclick = (e) => {
      if (e.target.closest(".loupe-floating-bar, .loupe-top-pill")) return;
      if (loupeMoved) {
        loupeMoved = false;
        return;
      }
      if (state.loupeZoom === 1) state.loupeZoom = 2;
      else {
        state.loupeZoom = 1;
        state.loupePanX = 0;
        state.loupePanY = 0;
      }
      applyLoupeTransform();
    };
    $("loupeStage").onwheel = (e) => {
      e.preventDefault();
      state.loupeZoom = Math.max(1, Math.min(4, state.loupeZoom + (e.deltaY < 0 ? 0.35 : -0.35)));
      if (state.loupeZoom === 1) {
        state.loupePanX = 0;
        state.loupePanY = 0;
      }
      applyLoupeTransform();
    };

    // Inspector manual weight buttons
    $("inspWeightControls").onclick = (e) => {
      const btn = e.target.closest(".weight-btn");
      if (!btn || !state.selectedPhotoId) return;
      if (btn.dataset.abs !== undefined) {
        applyPhotoManualWeight(state.selectedPhotoId, Number(btn.dataset.abs), true);
      } else if (btn.dataset.delta !== undefined) {
        applyPhotoManualWeight(state.selectedPhotoId, Number(btn.dataset.delta), false);
      }
    };

    $("btnGroupAuto").onclick = async () => {
      if (state.activeGroupId === null) return;
      try {
        const res = await api(`/api/group/${state.activeGroupId}/auto-select`, { method: "POST" });
        state.groupPhotos = res.photos || [];
        if (res.summary) applySummary(res.summary);
        await selectGroup(state.activeGroupId);
        toast("已按 AI 推荐重选本组", "info", 1800);
      } catch (err) {
        toast(err.message, "error");
      }
    };

    $("btnGroupKeepAll").onclick = () => {
      const ids = state.groupPhotos.map((p) => p.id);
      setPhotoDecision(ids, "keep");
    };
    $("btnGroupCompare").onclick = openCompare;
    $("btnGroupReviewed").onclick = async () => {
      if (state.activeGroupId === null) return;
      try {
        const grp = state.groups.find((g) => g.group_id === state.activeGroupId);
        const nextVal = !(grp && grp.reviewed);
        await api(`/api/group/${state.activeGroupId}/reviewed`, {
          method: "POST",
          body: JSON.stringify({ reviewed: nextVal }),
        });
        if (grp) grp.reviewed = nextVal ? 1 : 0;
        renderGroupSidebar();
        if (nextVal) moveGroupStep(1);
      } catch (err) {
        toast(err.message, "error");
      }
    };

    // Inspector buttons
    $("inspBtnKeep").onclick = () => {
      if (state.selectedPhotoId) setPhotoDecision([state.selectedPhotoId], "keep");
    };
    $("inspBtnReject").onclick = () => {
      if (state.selectedPhotoId) setPhotoDecision([state.selectedPhotoId], "reject");
    };
    $("btnInspectLightbox").onclick = () => openLightbox();
    $("btnOpenInExplorer").onclick = () => {
      api("/api/open-photo-in-explorer", {
        method: "POST",
        body: JSON.stringify({ photo_id: state.selectedPhotoId }),
      });
    };

    // All photos controls
    $("allFilterTabs").onclick = (e) => {
      const btn = e.target.closest(".filter-chip[data-filter]");
      if (!btn) return;
      state.allFilter = btn.dataset.filter;
      state.allOffset = 0;
      syncFilterChip("allFilterTabs", state.allFilter);
      loadAllPhotos();
    };
    $("allSortSelect").onchange = () => {
      state.allSort = $("allSortSelect").value;
      state.allOffset = 0;
      loadAllPhotos();
    };
    $("btnAllPrevPage").onclick = () => {
      state.allOffset = Math.max(0, state.allOffset - state.allLimit);
      loadAllPhotos();
    };
    $("btnAllNextPage").onclick = () => {
      state.allOffset += state.allLimit;
      loadAllPhotos();
    };

    // Staging & XMP
    $("btnMoveStaging").onclick = async () => {
      const btn = $("btnMoveStaging");
      try {
        const rejectCnt = state.summary?.reject_count || 0;
        const reclaim = formatBytes(state.summary?.reclaim_bytes || 0);
        if (!rejectCnt) {
          toast("当前没有已淘汰的照片需要移入 _待删除", "warn");
          return;
        }
        const ok = await askConfirm(
          "将淘汰照片移入 _待删除 隔离区",
          `即将把 ${rejectCnt} 组已淘汰照片（含同名配对的 RAW / JPG / XMP，共 ${reclaim}）安全移动到当前根目录下的「_待删除」文件夹。\n\n移动后仍支持一键还原，不会立即销毁文件。`,
          "安全移入 _待删除",
          false
        );
        if (!ok) return;
        btn.disabled = true;
        btn.textContent = "正在移入 _待删除...";
        const res = await api("/api/staging/move", { method: "POST" });
        if (res.moved_photos > 0) {
          const warnNote = res.failed_count > 0 ? `（另有 ${res.failed_count} 个文件被占用跳过）` : "";
          toast(`已安全移入 ${res.moved_photos} 组（${res.moved_files} 个文件）至 _待删除${warnNote}`, "success", 4000);
        } else if (res.failed_count > 0) {
          toast(`移动失败：${res.failed_count} 个文件可能正被其他软件占用`, "error", 5000);
        } else {
          toast("未发现可移动的淘汰文件（可能已被外部移动）", "warn");
        }
        if (res.summary) applySummary(res.summary);
        await refreshSummaryAndCurrentView();
      } catch (err) {
        toast(`移入 _待删除 失败: ${err.message}`, "error", 5000);
      } finally {
        btn.disabled = false;
        btn.textContent = "将淘汰移入 _待删除";
      }
    };

    $("btnOpenStagingDir").onclick = async () => {
      try {
        await api("/api/staging/open", { method: "POST" });
      } catch (err) {
        toast(err.message, "error");
      }
    };
    $("btnRestoreAllStaged").onclick = async () => {
      try {
        const res = await api("/api/staging/restore", {
          method: "POST",
          body: JSON.stringify({}),
        });
        toast(`已还原 ${res.restored_photos} 组照片到原位置`, "success");
        if (res.summary) applySummary(res.summary);
        await loadStagingStatus();
      } catch (err) {
        toast(err.message, "error");
      }
    };

    $("btnPurgeRecycle").onclick = async () => {
      try {
        const ok = await askConfirm(
          "移入 Windows 回收站",
          "确认把 _待删除 文件夹里的所有隔离底片移入系统回收站吗？",
          "移入回收站",
          true
        );
        if (!ok) return;
        const res = await api("/api/staging/purge", {
          method: "POST",
          body: JSON.stringify({ mode: "recycle" }),
        });
        toast(`已将 ${res.purged_files} 个文件移入回收站`, "success");
        if (res.summary) applySummary(res.summary);
        await loadStagingStatus();
      } catch (err) {
        toast(err.message, "error");
      }
    };

    $("btnPurgePermanent").onclick = async () => {
      try {
        const ok = await askConfirm(
          "高危操作：彻底永久删除",
          "注意！彻底删除后文件将无法从 Windows 回收站找回！\n建议优先使用「移入回收站」。仍确定要彻底销毁 _待删除 中的全部文件吗？",
          "我已确认，彻底删除",
          true
        );
        if (!ok) return;
        const res = await api("/api/staging/purge", {
          method: "POST",
          body: JSON.stringify({ mode: "permanent" }),
        });
        toast(`已彻底释放 ${formatBytes(res.purged_bytes)} 硬盘空间`, "warn");
        if (res.summary) applySummary(res.summary);
        await loadStagingStatus();
      } catch (err) {
        toast(err.message, "error");
      }
    };

    $("btnExportXmp").onclick = async () => {
      try {
        const res = await api("/api/export-xmp", { method: "POST" });
        toast(`已写入 ${res.exported} 个 Adobe XMP 评分文件 (5星保留 / 1星淘汰)`, "success");
      } catch (err) {
        toast(err.message, "error");
      }
    };

    // Lightbox interactions
    $("lbCloseBtn").onclick = closeLightbox;
    $("lbKeepBtn").onclick = () => {
      if (state.selectedPhotoId) setPhotoDecision([state.selectedPhotoId], "keep");
    };
    $("lbRejectBtn").onclick = () => {
      if (state.selectedPhotoId) setPhotoDecision([state.selectedPhotoId], "reject");
    };
    $("lbZoomBtn").onclick = () => {
      state.lbZoom = state.lbZoom === 1 ? 2 : 1;
      state.lbPanX = 0;
      state.lbPanY = 0;
      applyLightboxTransform();
    };
    let lbMoved = false;
    $("lbStage").onmousedown = (e) => {
      if (e.target.closest(".lb-face-strip") || state.lbZoom <= 1) return;
      state.lbDragging = true;
      lbMoved = false;
      state.lbDragStartX = e.clientX - state.lbPanX;
      state.lbDragStartY = e.clientY - state.lbPanY;
    };
    $("lbStage").onclick = (e) => {
      if (e.target.closest(".lb-face-strip")) return;
      if (lbMoved) {
        lbMoved = false;
        return;
      }
      if (state.lbZoom === 1) {
        state.lbZoom = 2;
      } else {
        state.lbZoom = 1;
        state.lbPanX = 0;
        state.lbPanY = 0;
      }
      applyLightboxTransform();
    };
    $("lbStage").onwheel = (e) => {
      e.preventDefault();
      state.lbZoom = Math.max(1, Math.min(4, state.lbZoom + (e.deltaY < 0 ? 0.35 : -0.35)));
      if (state.lbZoom === 1) {
        state.lbPanX = 0;
        state.lbPanY = 0;
      }
      applyLightboxTransform();
    };

    // Compare interactions
    $("cmpCloseBtn").onclick = closeCompare;
    $("cmpResetZoom").onclick = () => {
      state.cmpZoom = state.cmpZoom === 1 ? 2 : 1;
      state.cmpPanX = 0;
      state.cmpPanY = 0;
      applyCompareTransform();
    };
    window.addEventListener("mousemove", (e) => {
      if (state.loupeDragging) {
        const nx = e.clientX - state.loupeDragStartX;
        const ny = e.clientY - state.loupeDragStartY;
        if (Math.hypot(nx - state.loupePanX, ny - state.loupePanY) > 3) loupeMoved = true;
        state.loupePanX = nx;
        state.loupePanY = ny;
        applyLoupeTransform();
      }
      if (state.lbDragging) {
        const nx = e.clientX - state.lbDragStartX;
        const ny = e.clientY - state.lbDragStartY;
        if (Math.hypot(nx - state.lbPanX, ny - state.lbPanY) > 3) lbMoved = true;
        state.lbPanX = nx;
        state.lbPanY = ny;
        applyLightboxTransform();
      }
      if (state.cmpDragging) {
        state.cmpPanX = e.clientX - state.cmpDragStartX;
        state.cmpPanY = e.clientY - state.cmpDragStartY;
        applyCompareTransform();
      }
    });
    window.addEventListener("mouseup", () => {
      state.loupeDragging = false;
      state.lbDragging = false;
      state.cmpDragging = false;
      state.retouchSplitDragging = false;
      state.retouchPanning = false;
    });

    // AI Retouch Studio events
    bindRetouchEvents();

    // Help modal
    $("btnHelp").onclick = () => $("helpModal").classList.remove("hidden");
    $("helpCloseBtn").onclick = () => $("helpModal").classList.add("hidden");
    $("helpModal").onclick = (e) => {
      if (e.target === $("helpModal")) $("helpModal").classList.add("hidden");
    };

    // Global keyboard shortcuts
    window.addEventListener("keydown", handleKeydown);
  }

  function movePhotoStep(delta) {
    const list = getActivePhotoList();
    if (!list.length) return;
    const idx = list.findIndex((p) => p.id === state.selectedPhotoId);
    const nextIdx = idx < 0 ? 0 : Math.max(0, Math.min(list.length - 1, idx + delta));
    const targetId = list[nextIdx].id;
    selectPhoto(targetId);
    if (state.lbOpen) updateLightboxState(list);
  }

  function moveGroupStep(delta) {
    if (!state.groups.length) return;
    const idx = state.groups.findIndex((g) => g.group_id === state.activeGroupId);
    const nextIdx = idx < 0 ? 0 : Math.max(0, Math.min(state.groups.length - 1, idx + delta));
    selectGroup(state.groups[nextIdx].group_id);
  }

  function handleKeydown(e) {
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;

    if (e.ctrlKey && e.key.toLowerCase() === "z") {
      e.preventDefault();
      undoLastDecision();
      return;
    }
    if (e.key === "Escape") {
      if (state.lbOpen) closeLightbox();
      else if (state.cmpOpen) closeCompare();
      else if (!$("weightsModal").classList.contains("hidden")) $("weightsModal").classList.add("hidden");
      else $("helpModal").classList.add("hidden");
      return;
    }
    if (e.key === "?" || (e.shiftKey && e.key === "/")) {
      $("helpModal").classList.toggle("hidden");
      return;
    }
    if (!state.summary || !state.summary.loaded) return;

    if (e.key === " ") {
      e.preventDefault();
      if (state.lbOpen) closeLightbox();
      else if (!state.cmpOpen) openLightbox();
      return;
    }
    if (e.key.toLowerCase() === "g" && state.activeTab === "groups") {
      e.preventDefault();
      setCenterViewMode("grid");
      return;
    }
    if (e.key.toLowerCase() === "e" && state.activeTab === "groups") {
      e.preventDefault();
      setCenterViewMode("loupe");
      return;
    }
    if (e.key.toLowerCase() === "s" && state.activeTab === "groups") {
      e.preventDefault();
      if (state.selectedPhotoId) {
        if (e.shiftKey) applyPhotoManualWeight(state.selectedPhotoId, 0, true);
        else applyPhotoManualWeight(state.selectedPhotoId, 15, false);
      }
      return;
    }
    if (e.key.toLowerCase() === "c" && state.activeTab === "groups") {
      e.preventDefault();
      if (state.cmpOpen) closeCompare();
      else openCompare();
      return;
    }
    if (e.key.toLowerCase() === "p" || e.key === "1") {
      e.preventDefault();
      if (state.selectedPhotoId) setPhotoDecision([state.selectedPhotoId], "keep");
      return;
    }
    if (e.key.toLowerCase() === "x" || e.key === "0") {
      e.preventDefault();
      if (state.selectedPhotoId) setPhotoDecision([state.selectedPhotoId], "reject");
      return;
    }
    if (e.key.toLowerCase() === "a" && state.activeTab === "groups") {
      e.preventDefault();
      $("btnGroupAuto").click();
      return;
    }
    if (e.key === "ArrowRight") {
      e.preventDefault();
      movePhotoStep(1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      movePhotoStep(-1);
    } else if ((e.key === "ArrowDown" || e.key === "]") && !state.lbOpen && state.activeTab === "groups") {
      e.preventDefault();
      moveGroupStep(1);
    } else if ((e.key === "ArrowUp" || e.key === "[") && !state.lbOpen && state.activeTab === "groups") {
      e.preventDefault();
      moveGroupStep(-1);
    }
  }

  // -------------------- AI Retouch Studio --------------------

  async function ensureRetouchPresetsLoaded() {
    if (state.retouchPresets.length) return;
    const data = await api("/api/retouch/presets");
    state.retouchPresets = data.presets || [];
    state.oneClickModes = data.one_click_modes || {};
    state.defaultRecipe = data.default_recipe || {};
    if (!state.retouchRecipe) {
      state.retouchRecipe = { ...state.defaultRecipe };
    }
    renderRetouchPresets();
  }

  function renderRetouchPresets() {
    const grid = $("retouchPresetGrid");
    if (!grid) return;
    const cur = state.retouchRecipe?.preset || "none";
    grid.innerHTML = state.retouchPresets
      .map(
        (p) => `
      <div class="preset-card ${p.id === cur ? "active" : ""}" data-preset="${escapeHtml(p.id)}" title="${escapeHtml(p.desc)}">
        <span class="preset-swatch" style="background:linear-gradient(135deg, ${p.swatch[0]}, ${p.swatch[1]})"></span>
        <span>${escapeHtml(p.name)}</span>
      </div>`
      )
      .join("");

    grid.querySelectorAll(".preset-card").forEach((card) => {
      card.onclick = () => {
        if (!state.retouchRecipe) state.retouchRecipe = { ...state.defaultRecipe };
        state.retouchRecipe.preset = card.dataset.preset;
        syncRetouchControlsUI();
        scheduleRetouchPreview(40);
      };
    });
  }

  function syncRetouchControlsUI() {
    const r = state.retouchRecipe || state.defaultRecipe || {};
    $("retouchPresetGrid")
      .querySelectorAll(".preset-card")
      .forEach((c) => c.classList.toggle("active", c.dataset.preset === (r.preset || "none")));

    document.querySelectorAll("#tabRetouch input[data-key]").forEach((inp) => {
      const k = inp.dataset.key;
      if (inp.type === "checkbox") {
        inp.checked = Boolean(r[k]);
      } else {
        const val = Math.round(Number(r[k] ?? 0));
        inp.value = String(val);
        const valEl = $(`val_${k}`);
        if (valEl) valEl.textContent = k === "preset_strength" ? `${val}%` : String(val);
      }
    });
  }

  function applyRetouchSplitUI() {
    const edited = $("retouchEditedImg");
    const handle = $("retouchSplitHandle");
    const btnSplit = $("btnToggleSplit");
    if (state.retouchSplitEnabled) {
      handle.classList.remove("hidden");
      handle.style.left = `${state.retouchSplitPct}%`;
      edited.style.clipPath = `inset(0 ${100 - state.retouchSplitPct}% 0 0)`;
      btnSplit.classList.add("active-toggle");
    } else {
      handle.classList.add("hidden");
      edited.style.clipPath = "none";
      btnSplit.classList.remove("active-toggle");
    }
  }

  function applyRetouchZoomUI() {
    const box = $("retouchImgBox");
    box.style.transform = `translate(${state.retouchPanX}px, ${state.retouchPanY}px) scale(${state.retouchZoom})`;
    $("btnRetouchZoom").textContent =
      state.retouchZoom === 1 ? "100% 放大看皮肤" : `退出放大 (${Math.round(state.retouchZoom * 100)}%)`;
  }

  async function openRetouchStudio(preferredPhotoId = null) {
    try {
      await ensureRetouchPresetsLoaded();
      await loadRetouchPhotoList(true, preferredPhotoId);
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function loadRetouchPhotoList(autoSelect = false, preferredPhotoId = null) {
    const data = await api(
      `/api/photos?filter=${state.retouchListFilter}&sort=time&offset=${state.retouchOffset}&limit=${state.retouchLimit}`
    );
    state.retouchPhotos = data.photos || [];
    state.retouchTotal = data.total || 0;

    if (autoSelect && !state.retouchPhotos.length && state.retouchListFilter === "keep") {
      state.retouchListFilter = "all";
      syncFilterChip("retouchListFilter", "all");
      return loadRetouchPhotoList(true, preferredPhotoId);
    }

    renderRetouchSidebar();
    const targetId =
      preferredPhotoId ||
      (state.retouchPhotos.some((p) => p.id === state.retouchPhotoId)
        ? state.retouchPhotoId
        : state.selectedPhotoId && state.retouchPhotos.some((p) => p.id === state.selectedPhotoId)
        ? state.selectedPhotoId
        : state.retouchPhotos[0]?.id || null);

    if (targetId) {
      selectRetouchPhoto(targetId);
    }
  }

  function renderRetouchSidebar() {
    const listEl = $("retouchPhotoList");
    if (!state.retouchPhotos.length) {
      listEl.innerHTML = `<div class="empty-hint" style="padding:12px;">暂无符合条件的照片。</div>`;
    } else {
      listEl.innerHTML = state.retouchPhotos
        .map((p) => {
          const active = p.id === state.retouchPhotoId ? "active" : "";
          const tunedBadge = p.retouch ? `<span class="tag-chip tag-good">已调</span>` : "";
          return `
          <div class="group-item ${active}" data-pid="${p.id}">
            <img class="group-thumb" src="/api/photo/${p.id}/thumb" loading="lazy" alt="" />
            <div class="group-item-info">
              <div class="group-item-top">
                <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(p.stem)}</span>
                ${tunedBadge}
              </div>
              <div class="group-item-sub">
                <span>${escapeHtml(p.format_label)}</span>
                <span>${Math.round(p.ai_score)}分</span>
              </div>
            </div>
          </div>`;
        })
        .join("");

      listEl.querySelectorAll(".group-item").forEach((el) => {
        el.onclick = () => selectRetouchPhoto(Number(el.dataset.pid));
      });
    }
    const startIdx = state.retouchTotal ? state.retouchOffset + 1 : 0;
    const endIdx = Math.min(state.retouchTotal, state.retouchOffset + state.retouchPhotos.length);
    $("retouchListInfo").textContent = `${startIdx}-${endIdx} / ${state.retouchTotal} 张`;
    $("btnRetouchPrevPage").disabled = state.retouchOffset <= 0;
    $("btnRetouchNextPage").disabled = state.retouchOffset + state.retouchLimit >= state.retouchTotal;
  }

  function selectRetouchPhoto(photoId) {
    state.retouchPhotoId = photoId;
    state.selectedPhotoId = photoId;
    state.retouchZoom = 1;
    state.retouchPanX = 0;
    state.retouchPanY = 0;
    applyRetouchZoomUI();
    renderRetouchSidebar();

    const photo = state.retouchPhotos.find((p) => p.id === photoId);
    if (!photo) return;

    $("retouchFilename").textContent = photo.primary_rel_path;
    const savedGlobal = state.summary?.settings?.retouch_recipe;
    state.retouchRecipe = {
      ...(state.defaultRecipe || {}),
      ...(photo.retouch || savedGlobal || {}),
    };
    syncRetouchControlsUI();

    const origUrl = `/api/photo/${photo.id}/preview?size=medium`;
    $("retouchOrigImg").src = origUrl;
    $("retouchEditedImg").src = origUrl;
    applyRetouchSplitUI();
    scheduleRetouchPreview(20);
  }

  function scheduleRetouchPreview(delayMs = 120) {
    if (!state.retouchPhotoId) return;
    if (state.retouchDebounceTimer) clearTimeout(state.retouchDebounceTimer);
    state.retouchDebounceTimer = setTimeout(async () => {
      if (state.retouchAbortCtrl) state.retouchAbortCtrl.abort();
      const ctrl = new AbortController();
      state.retouchAbortCtrl = ctrl;
      $("retouchLoadingPill").classList.remove("hidden");

      try {
        const res = await fetch("/api/retouch/preview", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            photo_id: state.retouchPhotoId,
            recipe: state.retouchRecipe,
          }),
          signal: ctrl.signal,
        });
        if (!res.ok) {
          throw new Error(`预览生成失败 (${res.status})`);
        }
        const facesTotal = Number(res.headers.get("X-Faces-Retouched") || "0");
        $("retouchFaceBadge").textContent =
          facesTotal > 0
            ? `已识别 ${facesTotal} 张人脸 · 智能美颜可用`
            : "风景/静物 · 自动跳过美颜";

        const blob = await res.blob();
        const objUrl = URL.createObjectURL(blob);
        if (state.retouchPreviewObjUrl) URL.revokeObjectURL(state.retouchPreviewObjUrl);
        state.retouchPreviewObjUrl = objUrl;
        $("retouchEditedImg").src = objUrl;
      } catch (err) {
        if (err.name !== "AbortError") toast(err.message, "error");
      } finally {
        if (state.retouchAbortCtrl === ctrl) {
          $("retouchLoadingPill").classList.add("hidden");
        }
      }
    }, delayMs);
  }

  async function applyOneClickMode(modeKey) {
    const mode = state.oneClickModes[modeKey];
    if (!mode) return;
    state.retouchRecipe = { ...(state.defaultRecipe || {}), ...mode.recipe };
    syncRetouchControlsUI();
    scheduleRetouchPreview(20);
    if (state.retouchPhotoId) {
      try {
        await api("/api/retouch/save", {
          method: "POST",
          body: JSON.stringify({
            photo_id: state.retouchPhotoId,
            recipe: modeKey === "reset" ? null : state.retouchRecipe,
          }),
        });
        const p = state.retouchPhotos.find((x) => x.id === state.retouchPhotoId);
        if (p) p.retouch = modeKey === "reset" ? null : { ...state.retouchRecipe };
        renderRetouchSidebar();
        toast(`已应用「${mode.name}」`, "success", 2000);
      } catch (err) {
        toast(err.message, "error");
      }
    }
  }

  function startRetouchExportPolling() {
    if (state.retouchExportTimer) clearInterval(state.retouchExportTimer);
    $("retouchExportProgress").classList.remove("hidden");
    $("btnCancelRetouchExport").classList.remove("hidden");
    let finished = false;
    const poll = async () => {
      if (finished) return;
      try {
        const s = await api("/api/retouch/export/status");
        if (finished) return;
        const pct = s.total > 0 ? Math.round((s.processed / s.total) * 100) : 0;
        $("retouchExportBar").style.width = `${pct}%`;
        $("retouchExportStatus").textContent = `${s.phase || ""} (${s.processed}/${s.total})`;
        if (s.status !== "running") {
          finished = true;
          clearInterval(state.retouchExportTimer);
          state.retouchExportTimer = null;
          $("btnStartRetouchExport").disabled = false;
          $("btnCancelRetouchExport").classList.add("hidden");
          if (s.status === "completed") {
            toast(`导出完成！已保存至 _AI精修成片 (${s.processed - s.failed} 张)`, "success", 4500);
          } else if (s.status === "cancelled") {
            toast("已停止批量导出", "warn");
          } else if (s.status === "error") {
            toast(`导出出错: ${s.error}`, "error", 5000);
          }
        }
      } catch (_) {}
    };
    state.retouchExportTimer = setInterval(poll, 500);
    poll();
  }

  function bindRetouchEvents() {
    $("btnJumpToRetouch").onclick = () => {
      if (state.selectedPhotoId) switchTab("retouch", state.selectedPhotoId);
    };
    $("loupeRetouchBtn").onclick = () => {
      if (state.selectedPhotoId) switchTab("retouch", state.selectedPhotoId);
    };

    $("retouchListFilter").onclick = (e) => {
      const btn = e.target.closest(".filter-chip[data-filter]");
      if (!btn) return;
      state.retouchListFilter = btn.dataset.filter;
      state.retouchOffset = 0;
      syncFilterChip("retouchListFilter", state.retouchListFilter);
      loadRetouchPhotoList(true);
    };
    $("btnRetouchPrevPage").onclick = () => {
      state.retouchOffset = Math.max(0, state.retouchOffset - state.retouchLimit);
      loadRetouchPhotoList(true);
    };
    $("btnRetouchNextPage").onclick = () => {
      state.retouchOffset += state.retouchLimit;
      loadRetouchPhotoList(true);
    };

    $("btnOneClickAutoP").onclick = () => applyOneClickMode("auto_p");
    $("btnOneClickAutoAdjust").onclick = () => applyOneClickMode("auto_adjust");
    $("btnOneClickAutoBeauty").onclick = () => applyOneClickMode("auto_beauty");
    $("btnOneClickReset").onclick = () => applyOneClickMode("reset");

    document.querySelectorAll("#tabRetouch input[data-key]").forEach((inp) => {
      const handler = () => {
        if (!state.retouchRecipe) state.retouchRecipe = { ...(state.defaultRecipe || {}) };
        const k = inp.dataset.key;
        if (inp.type === "checkbox") {
          state.retouchRecipe[k] = inp.checked;
        } else {
          const val = Number(inp.value);
          state.retouchRecipe[k] = val;
          const valEl = $(`val_${k}`);
          if (valEl) valEl.textContent = k === "preset_strength" ? `${val}%` : String(val);
        }
        scheduleRetouchPreview(120);
      };
      inp.addEventListener("input", handler);
      if (inp.type === "checkbox") inp.addEventListener("change", handler);
    });

    // Hold original comparison
    const showOrig = () => { $("retouchEditedImg").style.opacity = "0"; };
    const showEdited = () => { $("retouchEditedImg").style.opacity = "1"; };
    $("btnHoldOriginal").onmousedown = showOrig;
    $("btnHoldOriginal").onmouseup = showEdited;
    $("btnHoldOriginal").onmouseleave = showEdited;
    $("btnHoldOriginal").ontouchstart = showOrig;
    $("btnHoldOriginal").ontouchend = showEdited;

    $("btnToggleSplit").onclick = () => {
      state.retouchSplitEnabled = !state.retouchSplitEnabled;
      applyRetouchSplitUI();
    };
    $("btnRetouchZoom").onclick = () => {
      state.retouchZoom = state.retouchZoom === 1 ? 2.2 : 1;
      state.retouchPanX = 0;
      state.retouchPanY = 0;
      applyRetouchZoomUI();
    };

    $("retouchSplitHandle").onmousedown = (e) => {
      e.preventDefault();
      e.stopPropagation();
      state.retouchSplitDragging = true;
    };
    $("retouchStage").onmousedown = (e) => {
      if (e.target.closest("#retouchSplitHandle") || state.retouchZoom <= 1) return;
      state.retouchPanning = true;
      state.retouchPanStartX = e.clientX - state.retouchPanX;
      state.retouchPanStartY = e.clientY - state.retouchPanY;
    };
    window.addEventListener("mousemove", (e) => {
      if (state.retouchSplitDragging) {
        const rect = $("retouchStage").getBoundingClientRect();
        const pct = Math.max(5, Math.min(95, ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100));
        state.retouchSplitPct = pct;
        applyRetouchSplitUI();
      }
      if (state.retouchPanning) {
        state.retouchPanX = e.clientX - state.retouchPanStartX;
        state.retouchPanY = e.clientY - state.retouchPanStartY;
        applyRetouchZoomUI();
      }
    });

    $("btnRetouchSave").onclick = async () => {
      if (!state.retouchPhotoId) return;
      try {
        await api("/api/retouch/save", {
          method: "POST",
          body: JSON.stringify({ photo_id: state.retouchPhotoId, recipe: state.retouchRecipe }),
        });
        const p = state.retouchPhotos.find((x) => x.id === state.retouchPhotoId);
        if (p) p.retouch = { ...state.retouchRecipe };
        renderRetouchSidebar();
        toast("已保存当前照片后期参数", "success", 2000);
      } catch (err) {
        toast(err.message, "error");
      }
    };

    $("btnRetouchApplyAll").onclick = async () => {
      try {
        const res = await api("/api/retouch/apply-all", {
          method: "POST",
          body: JSON.stringify({ recipe: state.retouchRecipe }),
        });
        for (const p of state.retouchPhotos) {
          if (p.decision === "keep") p.retouch = { ...state.retouchRecipe };
        }
        renderRetouchSidebar();
        toast(`已同步当前后期方案至全部 ${res.updated_count} 张保留照片`, "success", 3000);
      } catch (err) {
        toast(err.message, "error");
      }
    };

    $("btnStartRetouchExport").onclick = async () => {
      try {
        $("btnStartRetouchExport").disabled = true;
        await api("/api/retouch/export/start", {
          method: "POST",
          body: JSON.stringify({
            recipe: state.retouchRecipe,
            quality_mode: $("selExportQuality").value || "fast",
          }),
        });
        startRetouchExportPolling();
      } catch (err) {
        $("btnStartRetouchExport").disabled = false;
        toast(err.message, "error");
      }
    };

    $("btnCancelRetouchExport").onclick = async () => {
      try {
        await api("/api/retouch/export/cancel", { method: "POST" });
      } catch (err) {
        toast(err.message, "error");
      }
    };

    $("btnOpenExportDir").onclick = async () => {
      try {
        await api("/api/retouch/open-export-dir", { method: "POST" });
      } catch (err) {
        toast(err.message, "error");
      }
    };
  }

  document.addEventListener("DOMContentLoaded", init);
})();

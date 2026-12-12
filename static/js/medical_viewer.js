/**
 * Interactive Medical Image Viewer (Offline HTML5 Canvas)
 * Hỗ trợ: Zoom/Pan, Real 12/16-bit DICOM WW/WL (VOI LUT) & 8-bit CSS Display Filter,
 * Invert âm bản, Thước đo khoảng cách (mm theo DICOM PixelSpacing hoặc px),
 * Bật/tắt layer đa kiến trúc (Ensemble / RT-DETR-L / YOLOv8m / YOLO11m / CTR / XAI Heatmap),
 * Sinh XAI đa tầng bất đồng bộ qua JOB_MANAGER (tránh timeout) + chuyển đổi bản đồ XAI từng mô hình,
 * và phản hồi Human-in-the-Loop (kẹp chặt tọa độ trong khung ảnh, không dùng innerHTML chống XSS).
 */
(function () {
    const state = {
        resultId: null,
        data: null,
        baseImg: null,
        overlayImg: null,
        baseMode: "original", // original | clahe | consensus
        overlayMode: "none",  // none | gradcam | hybrid_xai | finding_xai | finding_gradcam | model_xai
        activeModelXai: null,
        overlayUrl: null,
        xaiOpacity: 0.50,
        zoom: 1.0,
        panX: 0,
        panY: 0,
        brightness: 100,
        contrast: 100,
        invert: false,
        dicom: {
            active: false,
            defaultWc: 2048,
            defaultWw: 4096,
            wc: 2048,
            ww: 4096,
            usingRealWindow: false,
            debounceTimer: null,
        },
        layers: {
            ensemble: true,
            ctr: true,
            rtdetr_l: false,
            yolov8m: false,
            yolo11m: false,
            feedback: true,
        },
        tool: "pan", // pan | ruler | draw_box
        isDragging: false,
        dragStart: null,
        rulerPts: null, // {x1,y1,x2,y2} in image coords
        drawRect: null, // {x1,y1,x2,y2} in image coords
        perModelXai: {},
        xaiPollTimer: null,
    };

    const SEV_COLORS = { 3: "#ef4444", 2: "#f97316", 1: "#eab308" };
    const MODEL_COLORS = { rtdetr_l: "#a855f7", yolov8m: "#38bdf8", yolo11m: "#10b981" };

    function $(id) { return document.getElementById(id); }

    function getCsrfToken() {
        if (typeof window.getCsrfToken === "function") {
            return window.getCsrfToken();
        }
        const meta = document.querySelector('meta[name="csrf-token"]');
        return meta ? meta.getAttribute("content") : "";
    }

    function createEl(tag, className, text) {
        const el = document.createElement(tag);
        if (className) el.className = className;
        if (text !== undefined && text !== null) el.textContent = String(text);
        return el;
    }

    function clampToImage(pt) {
        if (!state.baseImg) return { x: 0, y: 0 };
        return {
            x: Math.max(0, Math.min(state.baseImg.width, pt.x)),
            y: Math.max(0, Math.min(state.baseImg.height, pt.y)),
        };
    }

    function loadImage(url) {
        return new Promise((resolve, reject) => {
            if (!url) { resolve(null); return; }
            const img = new Image();
            img.onload = () => resolve(img);
            img.onerror = (e) => reject(e);
            img.src = url + (url.includes("?") ? "&" : "?") + "t=" + Date.now();
        });
    }

    function computeFit(canvas, img) {
        const scale = Math.min(canvas.width / img.width, canvas.height / img.height) * 0.96;
        return { scale };
    }

    function screenToImage(canvas, clientX, clientY, clamp = false) {
        const rect = canvas.getBoundingClientRect();
        const sx = (clientX - rect.left) * (canvas.width / rect.width);
        const sy = (clientY - rect.top) * (canvas.height / rect.height);
        if (!state.baseImg) return { x: 0, y: 0 };
        const fit = computeFit(canvas, state.baseImg);
        const ix = (sx - canvas.width / 2 - state.panX) / (fit.scale * state.zoom) + state.baseImg.width / 2;
        const iy = (sy - canvas.height / 2 - state.panY) / (fit.scale * state.zoom) + state.baseImg.height / 2;
        const pt = { x: ix, y: iy };
        return clamp ? clampToImage(pt) : pt;
    }

    function renderCanvas() {
        const canvas = $("mvCanvas");
        if (!canvas || !state.baseImg) return;
        const ctx = canvas.getContext("2d");
        const img = state.baseImg;
        const fit = computeFit(canvas, img);
        const totalScale = fit.scale * state.zoom;

        ctx.save();
        ctx.fillStyle = "#0b0f19";
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        ctx.translate(canvas.width / 2 + state.panX, canvas.height / 2 + state.panY);
        ctx.scale(totalScale, totalScale);
        ctx.translate(-img.width / 2, -img.height / 2);

        // 1. Ảnh nền: nếu đang dùng DICOM 12/16-bit WW/WL thực thì không áp dụng lại CSS brightness/contrast/invert
        if (state.dicom.active && state.dicom.usingRealWindow && state.baseMode === "original") {
            ctx.filter = "none";
        } else {
            ctx.filter = `brightness(${state.brightness}%) contrast(${state.contrast}%) invert(${state.invert ? 100 : 0}%)`;
        }
        ctx.drawImage(img, 0, 0, img.width, img.height);
        ctx.filter = "none";

        // 2. Lớp phủ Heatmap XAI (nếu bật)
        if (state.overlayImg && state.overlayMode !== "none") {
            ctx.save();
            ctx.globalAlpha = state.xaiOpacity;
            ctx.drawImage(state.overlayImg, 0, 0, img.width, img.height);
            ctx.restore();
        }

        const lineW = Math.max(2, Math.round(Math.min(img.width, img.height) / 360));
        const fontPx = Math.max(14, Math.round(Math.min(img.width, img.height) / 48));

        // 3. Thước đo CTR tự động (từ Lung+Heart PSPNet)
        const ctr = state.data && state.data.ctr_meta;
        if (state.layers.ctr && ctr && ctr.heart_x1 !== undefined && ctr.thorax_x1 !== undefined) {
            ctx.lineWidth = lineW + 1;
            ctx.strokeStyle = "#38bdf8";
            ctx.beginPath();
            ctx.moveTo(ctr.thorax_x1, ctr.thorax_y);
            ctx.lineTo(ctr.thorax_x2, ctr.thorax_y);
            ctx.stroke();

            ctx.strokeStyle = ctr.is_cardiomegaly ? "#ef4444" : "#22c55e";
            ctx.beginPath();
            ctx.moveTo(ctr.heart_x1, ctr.heart_y);
            ctx.lineTo(ctr.heart_x2, ctr.heart_y);
            ctx.stroke();

            ctx.font = `bold ${fontPx}px Nunito, sans-serif`;
            ctx.fillStyle = ctr.is_cardiomegaly ? "#ef4444" : "#22c55e";
            ctx.fillText(`CTR = ${Number(ctr.ctr).toFixed(2)}`, ctr.heart_x1, Math.max(fontPx + 6, ctr.heart_y - 10));
        }

        // 4. Lớp box riêng từng model (nét đứt để so sánh trực quan RT-DETR vs YOLOv8 vs YOLO11)
        const rawOutputs = (state.data && state.data.raw_model_outputs) || {};
        ["rtdetr_l", "yolov8m", "yolo11m"].forEach((mKey) => {
            if (!state.layers[mKey] || !rawOutputs[mKey]) return;
            ctx.save();
            ctx.strokeStyle = MODEL_COLORS[mKey] || "#ffffff";
            ctx.lineWidth = Math.max(1.5, lineW * 0.85);
            ctx.setLineDash([8, 6]);
            rawOutputs[mKey].forEach((d) => {
                const [x1, y1, x2, y2] = d.bbox;
                ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                ctx.font = `600 ${Math.round(fontPx * 0.8)}px Nunito, sans-serif`;
                ctx.fillStyle = MODEL_COLORS[mKey];
                ctx.fillText(`${d.model_name} ${Math.round(d.confidence * 100)}%`, x1 + 4, Math.min(img.height - 6, y2 - 6));
            });
            ctx.restore();
        });

        // 5. Lớp box Hợp nhất Per-Class WBF
        if (state.layers.ensemble && state.data && state.data.findings) {
            state.data.findings.forEach((f, idx) => {
                const [x1, y1, x2, y2] = f.bbox;
                const col = SEV_COLORS[f.severity] || "#3b82f6";
                ctx.strokeStyle = col;
                ctx.lineWidth = lineW + 1;
                ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

                const lbl = `#${idx + 1} ${f.class_name} ${Math.round(f.confidence * 100)}% [${f.consensus_count}/${f.total_models}]`;
                ctx.font = `bold ${fontPx}px Nunito, sans-serif`;
                const tw = ctx.measureText(lbl).width + 12;
                const th = fontPx + 10;
                const ty = Math.max(th, y1);
                ctx.fillStyle = col;
                ctx.fillRect(x1, ty - th, tw, th);
                ctx.fillStyle = "#ffffff";
                ctx.fillText(lbl, x1 + 6, ty - 5);
            });
        }

        // 6. Lớp box phản hồi bác sĩ (tổn thương bị bỏ sót)
        if (state.layers.feedback && state.data && state.data.feedbacks) {
            state.data.feedbacks.forEach((fb) => {
                if (fb.verdict === "missed_lesion" && fb.bbox) {
                    const [x1, y1, x2, y2] = fb.bbox;
                    ctx.save();
                    ctx.strokeStyle = "#ec4899";
                    ctx.lineWidth = lineW + 1;
                    ctx.setLineDash([4, 4]);
                    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                    ctx.font = `bold ${fontPx}px Nunito, sans-serif`;
                    ctx.fillStyle = "#ec4899";
                    ctx.fillText(`BS bổ sung: ${fb.corrected_class_name || "Tổn thương"}`, x1, Math.max(fontPx + 4, y1 - 6));
                    ctx.restore();
                }
            });
        }

        // 7. Thước đo khoảng cách tương tác (Ruler)
        if (state.rulerPts) {
            const { x1, y1, x2, y2 } = state.rulerPts;
            ctx.save();
            ctx.strokeStyle = "#fde047";
            ctx.lineWidth = lineW + 1;
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();
            [[x1, y1], [x2, y2]].forEach(([px, py]) => {
                ctx.fillStyle = "#fde047";
                ctx.beginPath();
                ctx.arc(px, py, lineW * 2, 0, Math.PI * 2);
                ctx.fill();
            });
            const dx = x2 - x1;
            const dy = y2 - y1;
            const pxDist = Math.hypot(dx, dy);
            let distLabel = `${pxDist.toFixed(1)} px`;
            const ps = state.data && state.data.dicom_meta && state.data.dicom_meta.pixel_spacing;
            if (ps && ps.length >= 2) {
                const mmDist = Math.hypot(dx * ps[1], dy * ps[0]);
                distLabel = `${mmDist.toFixed(1)} mm (${pxDist.toFixed(0)} px)`;
            }
            ctx.font = `bold ${fontPx}px Nunito, sans-serif`;
            ctx.fillStyle = "#fde047";
            ctx.fillText(distLabel, (x1 + x2) / 2 + 8, (y1 + y2) / 2 - 8);
            ctx.restore();
        }

        // 8. Hình chữ nhật bác sĩ đang vẽ (Draw missed lesion — đã kẹp trong khung ảnh)
        if (state.drawRect) {
            const { x1, y1, x2, y2 } = state.drawRect;
            ctx.save();
            ctx.strokeStyle = "#f43f5e";
            ctx.fillStyle = "rgba(244, 63, 94, 0.15)";
            ctx.lineWidth = lineW + 1;
            ctx.fillRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1));
            ctx.strokeRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1));
            ctx.restore();
        }

        ctx.restore();
        const zoomBadge = $("mvZoomVal");
        if (zoomBadge) zoomBadge.textContent = `${Math.round(state.zoom * 100)}%`;
    }

    async function fetchDicomWindowedImage() {
        if (!state.data || !state.data.has_dicom || !state.data.dicom_window_url) return;
        const params = new URLSearchParams({
            wc: String(Math.round(state.dicom.wc)),
            ww: String(Math.max(1, Math.round(state.dicom.ww))),
            invert: state.invert ? "1" : "0",
        });
        const url = `${state.data.dicom_window_url}?${params.toString()}`;
        try {
            state.baseImg = await loadImage(url);
            state.dicom.usingRealWindow = true;
            renderCanvas();
        } catch (err) {
            console.error("[Viewer] Lỗi tải DICOM WW/WL:", err);
        }
    }

    function scheduleDicomWindowFetch() {
        if (!state.dicom.active || state.baseMode !== "original") return;
        clearTimeout(state.dicom.debounceTimer);
        state.dicom.debounceTimer = setTimeout(fetchDicomWindowedImage, 120);
    }

    function setupDicomControls(d) {
        const bar = $("mvDicomWindowBar");
        const modeBadge = $("mvFilterModeBadge");
        const hasDicom = Boolean(d && d.has_dicom && d.dicom_window_url);
        state.dicom.active = hasDicom;
        state.dicom.usingRealWindow = false;

        if (bar) bar.classList.toggle("d-none", !hasDicom);
        if (modeBadge) {
            modeBadge.textContent = hasDicom ? "DICOM 12/16-bit" : "8-bit Display";
            modeBadge.className = hasDicom ? "badge bg-success" : "badge bg-secondary";
        }
        if (!hasDicom) return;

        const dm = d.dicom_meta || {};
        const bits = Number(dm.bits_stored || 12);
        const maxRange = bits >= 14 ? 16384 : (bits >= 10 ? 4096 : 256);
        const defWc = (dm.window_center !== null && dm.window_center !== undefined) ? Number(dm.window_center) : Math.round(maxRange / 2);
        const defWw = (dm.window_width !== null && dm.window_width !== undefined && Number(dm.window_width) >= 1) ? Number(dm.window_width) : maxRange;

        state.dicom.defaultWc = defWc;
        state.dicom.defaultWw = defWw;
        state.dicom.wc = defWc;
        state.dicom.ww = defWw;

        const wcSlider = $("mvDicomWc");
        const wwSlider = $("mvDicomWw");
        if (wcSlider) {
            wcSlider.min = String(Math.min(0, Math.round(defWc - maxRange)));
            wcSlider.max = String(Math.max(maxRange, Math.round(defWc + maxRange)));
            wcSlider.value = String(Math.round(defWc));
        }
        if (wwSlider) {
            wwSlider.min = "32";
            wwSlider.max = String(Math.max(maxRange * 2, Math.round(defWw * 2)));
            wwSlider.value = String(Math.round(defWw));
        }
        if ($("mvDicomWcVal")) $("mvDicomWcVal").textContent = String(Math.round(defWc));
        if ($("mvDicomWwVal")) $("mvDicomWwVal").textContent = String(Math.round(defWw));
    }

    async function switchBaseMode(mode) {
        if (!state.data) return;
        state.baseMode = mode;
        document.querySelectorAll("[data-mv-base]").forEach((btn) => {
            btn.classList.toggle("active", btn.dataset.mvBase === mode);
        });
        if (mode === "original" && state.dicom.active && state.dicom.usingRealWindow) {
            await fetchDicomWindowedImage();
            return;
        }
        let url = state.data.original_url;
        if (mode === "clahe" && state.data.clahe_url) url = state.data.clahe_url;
        if (mode === "consensus" && state.data.consensus_url) url = state.data.consensus_url;
        state.baseImg = await loadImage(url);
        renderCanvas();
    }

    async function setOverlay(mode, url, modelKey = null) {
        state.overlayMode = mode;
        state.overlayUrl = url;
        state.activeModelXai = modelKey;
        if (mode === "none" || !url) {
            state.overlayImg = null;
        } else {
            state.overlayImg = await loadImage(url);
        }
        updatePerModelXaiButtons();
        renderCanvas();
    }

    function updatePerModelXaiButtons() {
        const bar = $("mvPerModelXaiBar");
        if (!bar) return;
        const map = state.perModelXai || {};
        const hasAny = Object.keys(map).some((k) => Boolean(map[k]));
        bar.classList.toggle("d-none", !hasAny);
        bar.querySelectorAll("[data-mv-model-xai]").forEach((btn) => {
            const mKey = btn.dataset.mvModelXai;
            const url = map[mKey];
            btn.disabled = !url;
            const isActive = state.overlayMode === "model_xai" && state.activeModelXai === mKey;
            btn.classList.toggle("btn-primary", isActive);
            btn.classList.toggle("btn-outline-secondary", !isActive);
        });
    }

    function renderSidePanel() {
        const d = state.data;
        if (!d) return;

        $("mvTitle").textContent = d.image_name || `Kết quả #${d.id}`;
        const uncColor = d.uncertainty_level === "High" ? "danger" : (d.uncertainty_level === "Medium" ? "warning" : "success");
        const modeLabel = d.mode_used === "deep_ensemble" ? "Hybrid Ensemble (3 mô hình)" : "Fast Mode (YOLOv8m)";

        // Xây dựng mvMetaBox hoàn toàn bằng DOM API (chống XSS tuyệt đối)
        const metaBox = $("mvMetaBox");
        metaBox.textContent = "";
        const badgeRow = createEl("div", "d-flex flex-wrap gap-2 mb-2");
        badgeRow.appendChild(createEl("span", "badge bg-primary", modeLabel));
        badgeRow.appendChild(createEl("span", `badge bg-${uncColor}`, `Bất định: ${d.uncertainty_level} (${Math.round((d.uncertainty_score || 0) * 100)}%)`));
        badgeRow.appendChild(createEl("span", "badge bg-dark", `${Math.round(d.latency_ms || 0)} ms`));
        if (d.vram_peak_mb) {
            badgeRow.appendChild(createEl("span", "badge bg-secondary", `VRAM: ${Math.round(d.vram_peak_mb)} MB`));
        }
        if (d.has_dicom) {
            badgeRow.appendChild(createEl("span", "badge bg-success", "DICOM PHI-Free"));
        }
        metaBox.appendChild(badgeRow);

        if (d.ctr_ratio) {
            const ctrBadge = d.ctr_meta && d.ctr_meta.is_cardiomegaly ? "danger" : "success";
            const ctrDiv = createEl("div", `alert alert-${ctrBadge} py-2 px-3 small mb-2 fw-bold`);
            ctrDiv.appendChild(createEl("i", "fas fa-heartbeat me-1"));
            ctrDiv.appendChild(document.createTextNode((d.ctr_meta && d.ctr_meta.interpretation) || (`CTR = ${d.ctr_ratio}`)));
            metaBox.appendChild(ctrDiv);
        }
        if (d.qc_messages && d.qc_messages.length > 0) {
            const qcDiv = createEl("div", "alert alert-warning py-2 px-3 small mb-2");
            qcDiv.appendChild(createEl("i", "fas fa-exclamation-triangle me-1"));
            qcDiv.appendChild(createEl("strong", "", "Cảnh báo QC: "));
            qcDiv.appendChild(document.createTextNode(d.qc_messages.join(" | ")));
            metaBox.appendChild(qcDiv);
        }

        // Danh sách tổn thương + nút XAI riêng + phản hồi bác sĩ (100% DOM API, không dùng innerHTML)
        const fBox = $("mvFindingsList");
        fBox.textContent = "";
        if (!d.findings || d.findings.length === 0) {
            const emptyAlert = createEl("div", `alert alert-${d.is_warning ? "warning" : "success"} small mb-2`);
            emptyAlert.appendChild(createEl("i", `fas fa-${d.is_warning ? "exclamation-circle" : "check-circle"} me-1`));
            emptyAlert.appendChild(document.createTextNode(d.ai_result || "Không phát hiện bất thường"));
            fBox.appendChild(emptyAlert);
        } else {
            d.findings.forEach((f, idx) => {
                const sevBadge = f.severity >= 3 ? "danger" : (f.severity === 2 ? "warning text-dark" : "info text-dark");
                const card = createEl("div", "border rounded-3 p-2 mb-2 bg-white shadow-sm");

                const topRow = createEl("div", "d-flex justify-content-between align-items-start");
                const titleWrap = createEl("div");
                titleWrap.appendChild(createEl("span", `badge bg-${sevBadge} me-1`, `#${idx + 1}`));
                titleWrap.appendChild(createEl("strong", "small", f.class_name_vi || f.class_name));
                const subLine = createEl("div", "text-muted", `${f.class_name} • ${f.anatomical_region || ""}`);
                subLine.style.fontSize = "0.75rem";
                titleWrap.appendChild(subLine);

                const confBadge = createEl("span", "badge bg-light text-dark border", `${Math.round(f.confidence * 100)}%`);
                topRow.appendChild(titleWrap);
                topRow.appendChild(confBadge);
                card.appendChild(topRow);

                const midRow = createEl("div", "d-flex justify-content-between align-items-center mt-1");
                midRow.style.fontSize = "0.75rem";
                const consSpan = createEl("span", "text-muted");
                consSpan.appendChild(createEl("i", "fas fa-layer-group me-1"));
                consSpan.appendChild(document.createTextNode("Đồng thuận: "));
                consSpan.appendChild(createEl("b", "", `${f.consensus_count}/${f.total_models}`));
                if (f.size_mm) {
                    consSpan.appendChild(document.createTextNode(` • ~${f.size_mm} mm`));
                }
                midRow.appendChild(consSpan);
                card.appendChild(midRow);

                const btnRow = createEl("div", "d-flex gap-1 mt-2 flex-wrap");

                const btnGrad = createEl("button", "btn btn-xs btn-outline-danger py-0 px-2 small");
                btnGrad.type = "button";
                btnGrad.disabled = !f.gradcam_url;
                btnGrad.appendChild(createEl("i", "fas fa-fire-alt me-1"));
                btnGrad.appendChild(document.createTextNode("Grad-CAM"));
                btnGrad.addEventListener("click", () => {
                    if (f.gradcam_url) setOverlay("finding_gradcam", f.gradcam_url);
                });

                const btnHybrid = createEl("button", "btn btn-xs btn-outline-primary py-0 px-2 small");
                btnHybrid.type = "button";
                btnHybrid.disabled = !f.xai_url;
                btnHybrid.appendChild(createEl("i", "fas fa-layer-group me-1"));
                btnHybrid.appendChild(document.createTextNode("Hybrid"));
                btnHybrid.addEventListener("click", () => {
                    if (f.xai_url) setOverlay("finding_xai", f.xai_url);
                });

                const btnCorrect = createEl("button", "btn btn-xs btn-outline-success py-0 px-2 small");
                btnCorrect.type = "button";
                btnCorrect.appendChild(createEl("i", "fas fa-check me-1"));
                btnCorrect.appendChild(document.createTextNode("Đúng"));
                btnCorrect.addEventListener("click", () => submitFeedback("correct", f.id));

                const btnFp = createEl("button", "btn btn-xs btn-outline-secondary py-0 px-2 small");
                btnFp.type = "button";
                btnFp.appendChild(createEl("i", "fas fa-times me-1"));
                btnFp.appendChild(document.createTextNode("Báo giả"));
                btnFp.addEventListener("click", () => submitFeedback("false_positive", f.id));

                btnRow.appendChild(btnGrad);
                btnRow.appendChild(btnHybrid);
                btnRow.appendChild(btnCorrect);
                btnRow.appendChild(btnFp);
                card.appendChild(btnRow);
                fBox.appendChild(card);
            });
        }

        // Trạng thái Grad-CAM & Hybrid XAI
        const xaiStatus = $("mvXaiStatus");
        xaiStatus.textContent = "";
        if (d.gradcam_url || d.xai_url) {
            const st = createEl("span", "text-success small fw-bold");
            st.appendChild(createEl("i", "fas fa-check-circle me-1"));
            st.appendChild(document.createTextNode("Grad-CAM & Hybrid XAI đã sẵn sàng"));
            xaiStatus.appendChild(st);
            $("mvBtnShowGradCam").disabled = !d.gradcam_url;
            $("mvBtnShowHybridXai").disabled = !d.xai_url;
        } else {
            xaiStatus.appendChild(createEl("span", "text-muted small", "Chưa sinh XAI (bấm nút để chạy Grad-CAM & EigenCAM bất đồng bộ trên GPU)"));
            $("mvBtnShowGradCam").disabled = true;
            $("mvBtnShowHybridXai").disabled = true;
        }

        updatePerModelXaiButtons();
        $("mvNarrative").textContent = d.clinical_narrative || "";
    }

    async function submitFeedback(verdict, findingId = null, extra = {}) {
        if (!state.resultId) return;
        const payload = Object.assign({ verdict, finding_id: findingId }, extra);
        const resp = await fetch(`/api/result/${state.resultId}/feedback`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "X-CSRFToken": getCsrfToken(),
            },
            body: JSON.stringify(payload),
        });
        const j = await resp.json();
        if (j.success) {
            const toast = $("mvToast");
            if (toast) {
                toast.textContent = j.message || "Đã lưu phản hồi!";
                toast.classList.remove("d-none");
                setTimeout(() => toast.classList.add("d-none"), 3000);
            }
            await reloadDataOnly();
        } else {
            alert(j.message || "Không thể lưu phản hồi");
        }
    }

    async function reloadDataOnly() {
        const resp = await fetch(`/api/result/${state.resultId}/details`);
        const j = await resp.json();
        if (j.success) {
            state.data = j;
            state.perModelXai = j.per_model_xai || {};
            renderSidePanel();
            renderCanvas();
        }
    }

    function setGenXaiBtnLabel(isBusy, text) {
        const btn = $("mvBtnGenXai");
        if (!btn) return;
        btn.disabled = isBusy;
        btn.textContent = "";
        if (isBusy) {
            btn.appendChild(createEl("span", "spinner-border spinner-border-sm me-1"));
            btn.appendChild(document.createTextNode(text || "Đang sinh XAI (GPU)..."));
        } else {
            btn.appendChild(createEl("i", "fas fa-fire me-1"));
            btn.appendChild(document.createTextNode("Sinh Grad-CAM & XAI (GPU)"));
        }
    }

    async function applyXaiResult(xaiPayload) {
        if (!state.data || !xaiPayload) return;
        state.data.xai_url = xaiPayload.xai_url;
        state.data.gradcam_url = xaiPayload.gradcam_url;
        state.perModelXai = xaiPayload.per_model_xai || {};
        (state.data.findings || []).forEach((f) => {
            if (xaiPayload.per_finding_xai && xaiPayload.per_finding_xai[String(f.id)]) {
                f.xai_url = xaiPayload.per_finding_xai[String(f.id)];
            }
            if (xaiPayload.per_finding_gradcam && xaiPayload.per_finding_gradcam[String(f.id)]) {
                f.gradcam_url = xaiPayload.per_finding_gradcam[String(f.id)];
            }
        });
        renderSidePanel();
        if (xaiPayload.gradcam_url) {
            await setOverlay("gradcam", xaiPayload.gradcam_url);
        } else if (xaiPayload.xai_url) {
            await setOverlay("hybrid_xai", xaiPayload.xai_url);
        }
    }

    async function generateXaiOnDemand() {
        if (!state.resultId) return;
        clearInterval(state.xaiPollTimer);
        setGenXaiBtnLabel(true, "Đang gửi hàng đợi XAI...");
        try {
            const resp = await fetch(`/api/result/${state.resultId}/xai`, {
                method: "POST",
                headers: { "X-CSRFToken": getCsrfToken() },
            });
            const j = await resp.json();
            if (!j.success) {
                alert(j.message || "Lỗi sinh XAI");
                setGenXaiBtnLabel(false);
                return;
            }
            if (j.async && j.job_id) {
                const jobId = j.job_id;
                state.xaiPollTimer = setInterval(async () => {
                    try {
                        const sResp = await fetch(`/api/job_status/${encodeURIComponent(jobId)}`);
                        const sj = await sResp.json();
                        setGenXaiBtnLabel(true, `${sj.progress || 0}% — ${sj.message || "Đang sinh XAI..."}`);
                        if (sj.status === "done") {
                            clearInterval(state.xaiPollTimer);
                            if (sj.xai) {
                                await applyXaiResult(sj.xai);
                            } else {
                                await reloadDataOnly();
                            }
                            setGenXaiBtnLabel(false);
                        } else if (sj.status === "error" || sj.status === "not_found" || sj.status === "forbidden") {
                            clearInterval(state.xaiPollTimer);
                            alert(sj.error || sj.message || "Lỗi sinh XAI bất đồng bộ");
                            setGenXaiBtnLabel(false);
                        }
                    } catch (pollErr) {
                        clearInterval(state.xaiPollTimer);
                        alert("Lỗi theo dõi tiến trình XAI: " + pollErr);
                        setGenXaiBtnLabel(false);
                    }
                }, 500);
            } else {
                await applyXaiResult(j);
                setGenXaiBtnLabel(false);
            }
        } catch (err) {
            alert("Lỗi kết nối khi sinh XAI: " + err);
            setGenXaiBtnLabel(false);
        }
    }

    function resetView() {
        state.zoom = 1.0;
        state.panX = 0;
        state.panY = 0;
        state.brightness = 100;
        state.contrast = 100;
        state.invert = false;
        state.rulerPts = null;
        state.drawRect = null;
        if ($("mvBright")) $("mvBright").value = 100;
        if ($("mvContrast")) $("mvContrast").value = 100;
        if (state.dicom.active) {
            state.dicom.wc = state.dicom.defaultWc;
            state.dicom.ww = state.dicom.defaultWw;
            state.dicom.usingRealWindow = false;
            if ($("mvDicomWc")) $("mvDicomWc").value = String(Math.round(state.dicom.defaultWc));
            if ($("mvDicomWw")) $("mvDicomWw").value = String(Math.round(state.dicom.defaultWw));
            if ($("mvDicomWcVal")) $("mvDicomWcVal").textContent = String(Math.round(state.dicom.defaultWc));
            if ($("mvDicomWwVal")) $("mvDicomWwVal").textContent = String(Math.round(state.dicom.defaultWw));
            if (state.data && state.baseMode === "original") {
                switchBaseMode("original");
                return;
            }
        }
        renderCanvas();
    }

    function bindEventsOnce() {
        const canvas = $("mvCanvas");
        if (!canvas || canvas.dataset.bound === "1") return;
        canvas.dataset.bound = "1";

        canvas.addEventListener("wheel", (e) => {
            e.preventDefault();
            const factor = e.deltaY < 0 ? 1.12 : 0.89;
            state.zoom = Math.max(0.5, Math.min(6.0, state.zoom * factor));
            renderCanvas();
        }, { passive: false });

        canvas.addEventListener("mousedown", (e) => {
            state.isDragging = true;
            if (state.tool === "pan") {
                state.dragStart = { x: e.clientX - state.panX, y: e.clientY - state.panY };
            } else if (state.tool === "ruler") {
                const pt = screenToImage(canvas, e.clientX, e.clientY, true);
                state.rulerPts = { x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y };
            } else if (state.tool === "draw_box") {
                const pt = screenToImage(canvas, e.clientX, e.clientY, true);
                state.drawRect = { x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y };
            }
            renderCanvas();
        });

        window.addEventListener("mousemove", (e) => {
            if (!state.isDragging) return;
            if (state.tool === "pan") {
                state.panX = e.clientX - state.dragStart.x;
                state.panY = e.clientY - state.dragStart.y;
            } else if (state.tool === "ruler" && state.rulerPts) {
                const pt = screenToImage(canvas, e.clientX, e.clientY, true);
                state.rulerPts.x2 = pt.x;
                state.rulerPts.y2 = pt.y;
            } else if (state.tool === "draw_box" && state.drawRect) {
                const pt = screenToImage(canvas, e.clientX, e.clientY, true);
                state.drawRect.x2 = pt.x;
                state.drawRect.y2 = pt.y;
            }
            renderCanvas();
        });

        window.addEventListener("mouseup", () => {
            if (!state.isDragging) return;
            state.isDragging = false;
            if (state.tool === "draw_box" && state.drawRect) {
                const r = state.drawRect;
                if (Math.abs(r.x2 - r.x1) > 10 && Math.abs(r.y2 - r.y1) > 10) {
                    $("mvMissedForm").classList.remove("d-none");
                }
            }
        });

        document.querySelectorAll("[data-mv-base]").forEach((btn) => {
            btn.addEventListener("click", () => switchBaseMode(btn.dataset.mvBase));
        });

        document.querySelectorAll("[data-mv-tool]").forEach((btn) => {
            btn.addEventListener("click", () => {
                state.tool = btn.dataset.mvTool;
                document.querySelectorAll("[data-mv-tool]").forEach((b) => b.classList.toggle("active", b === btn));
                canvas.style.cursor = state.tool === "pan" ? "grab" : "crosshair";
            });
        });

        document.querySelectorAll("[data-mv-layer]").forEach((chk) => {
            chk.addEventListener("change", () => {
                state.layers[chk.dataset.mvLayer] = chk.checked;
                renderCanvas();
            });
        });

        document.querySelectorAll("[data-mv-model-xai]").forEach((btn) => {
            btn.addEventListener("click", () => {
                const mKey = btn.dataset.mvModelXai;
                const url = state.perModelXai && state.perModelXai[mKey];
                if (!url) return;
                if (state.overlayMode === "model_xai" && state.activeModelXai === mKey) {
                    setOverlay("none", null, null);
                } else {
                    setOverlay("model_xai", url, mKey);
                }
            });
        });

        $("mvBright").addEventListener("input", (e) => {
            state.brightness = Number(e.target.value);
            state.dicom.usingRealWindow = false;
            renderCanvas();
        });
        $("mvContrast").addEventListener("input", (e) => {
            state.contrast = Number(e.target.value);
            state.dicom.usingRealWindow = false;
            renderCanvas();
        });
        $("mvXaiOpacity").addEventListener("input", (e) => { state.xaiOpacity = Number(e.target.value) / 100.0; renderCanvas(); });
        $("mvBtnInvert").addEventListener("click", () => {
            state.invert = !state.invert;
            if (state.dicom.active && state.baseMode === "original") {
                fetchDicomWindowedImage();
            } else {
                renderCanvas();
            }
        });

        // Điều khiển DICOM 12/16-bit WW/WL thực
        const wcSlider = $("mvDicomWc");
        const wwSlider = $("mvDicomWw");
        if (wcSlider) {
            wcSlider.addEventListener("input", (e) => {
                state.dicom.wc = Number(e.target.value);
                if ($("mvDicomWcVal")) $("mvDicomWcVal").textContent = String(Math.round(state.dicom.wc));
                scheduleDicomWindowFetch();
            });
        }
        if (wwSlider) {
            wwSlider.addEventListener("input", (e) => {
                state.dicom.ww = Number(e.target.value);
                if ($("mvDicomWwVal")) $("mvDicomWwVal").textContent = String(Math.round(state.dicom.ww));
                scheduleDicomWindowFetch();
            });
        }
        function applyDicomPreset(wc, ww) {
            state.dicom.wc = wc;
            state.dicom.ww = ww;
            if (wcSlider) wcSlider.value = String(Math.round(wc));
            if (wwSlider) wwSlider.value = String(Math.round(ww));
            if ($("mvDicomWcVal")) $("mvDicomWcVal").textContent = String(Math.round(wc));
            if ($("mvDicomWwVal")) $("mvDicomWwVal").textContent = String(Math.round(ww));
            if (state.baseMode !== "original") {
                state.baseMode = "original";
                document.querySelectorAll("[data-mv-base]").forEach((btn) => {
                    btn.classList.toggle("active", btn.dataset.mvBase === "original");
                });
            }
            fetchDicomWindowedImage();
        }
        if ($("mvPresetDicomDefault")) {
            $("mvPresetDicomDefault").addEventListener("click", () => applyDicomPreset(state.dicom.defaultWc, state.dicom.defaultWw));
        }
        if ($("mvPresetLung")) {
            $("mvPresetLung").addEventListener("click", () => applyDicomPreset(state.dicom.defaultWc * 0.85, state.dicom.defaultWw * 0.70));
        }
        if ($("mvPresetMediastinum")) {
            $("mvPresetMediastinum").addEventListener("click", () => applyDicomPreset(state.dicom.defaultWc * 1.10, state.dicom.defaultWw * 0.45));
        }

        $("mvBtnZoomIn").addEventListener("click", () => { state.zoom = Math.min(6.0, state.zoom * 1.2); renderCanvas(); });
        $("mvBtnZoomOut").addEventListener("click", () => { state.zoom = Math.max(0.5, state.zoom / 1.2); renderCanvas(); });
        $("mvBtnReset").addEventListener("click", resetView);
        $("mvBtnGenXai").addEventListener("click", generateXaiOnDemand);
        $("mvBtnShowGradCam").addEventListener("click", () => {
            if (state.overlayMode === "gradcam") {
                setOverlay("none", null);
            } else if (state.data && state.data.gradcam_url) {
                setOverlay("gradcam", state.data.gradcam_url);
            }
        });
        $("mvBtnShowHybridXai").addEventListener("click", () => {
            if (state.overlayMode === "hybrid_xai") {
                setOverlay("none", null);
            } else if (state.data && state.data.xai_url) {
                setOverlay("hybrid_xai", state.data.xai_url);
            }
        });
        $("mvBtnClearXai").addEventListener("click", () => setOverlay("none", null));

        $("mvBtnSaveMissed").addEventListener("click", async () => {
            if (!state.drawRect || !state.baseImg) return;
            const p1 = clampToImage({ x: state.drawRect.x1, y: state.drawRect.y1 });
            const p2 = clampToImage({ x: state.drawRect.x2, y: state.drawRect.y2 });
            const bbox = [Math.min(p1.x, p2.x), Math.min(p1.y, p2.y), Math.max(p1.x, p2.x), Math.max(p1.y, p2.y)];
            const clsId = parseInt($("mvMissedClass").value, 10);
            const note = $("mvMissedNote").value;
            await submitFeedback("missed_lesion", null, { corrected_class_id: clsId, bbox, note });
            state.drawRect = null;
            $("mvMissedForm").classList.add("d-none");
            $("mvMissedNote").value = "";
            state.tool = "pan";
            document.querySelectorAll("[data-mv-tool]").forEach((b) => b.classList.toggle("active", b.dataset.mvTool === "pan"));
        });
    }

    window.openMedicalViewer = async function (resultId) {
        bindEventsOnce();
        clearInterval(state.xaiPollTimer);
        state.resultId = resultId;
        state.overlayImg = null;
        state.overlayMode = "none";
        state.activeModelXai = null;
        state.perModelXai = {};
        resetView();

        const modalEl = $("medicalViewerModal");
        const modal = bootstrap.Modal.getOrCreateInstance(modalEl);
        modal.show();

        const resp = await fetch(`/api/result/${resultId}/details`);
        const j = await resp.json();
        if (!j.success) {
            alert(j.message || "Không thể tải dữ liệu ảnh");
            return;
        }
        state.data = j;
        state.perModelXai = j.per_model_xai || {};
        setupDicomControls(j);
        renderSidePanel();
        await switchBaseMode("original");
    };
})();

(function () {
            "use strict";

            const FRAME_INDEX = window.BRACE_FRAMES || {};
            const FPS = 15;
            const HOLD_MS = 720;
            const PWM_HZ = 300;
            const ITEM_GAP = 18;
            const TRACK_PAD = 16;
            const THUMB_GAP = 6;

            const pad4 = (value) => String(value).padStart(4, "0");
            const roundInt = (value) => Math.round(value).toLocaleString("en-US");
            const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));

            function fmtOffset(value, digits) {
                if (Math.abs(value) < 1e-9) return "0 T";
                return "−" + Math.abs(value).toFixed(digits) + " T";
            }

            function fmtOffsetShort(value) {
                if (Math.abs(value) < 1e-9) return "0";
                return "−" + Math.abs(value).toFixed(2) + "T";
            }

            class FrameStore {
                constructor(player) {
                    this.player = player;
                    this.scene = player.scene;
                    this.images = new Map();
                    this.pending = new Map();
                    this.token = 0;
                }

                key(index, kind) {
                    return index + ":" + kind;
                }

                url(index, kind) {
                    return "assets/frames/" + this.scene + "/" + kind + "_" + pad4(index) + ".webp";
                }

                get(index, kind) {
                    return this.images.get(this.key(index, kind));
                }

                load(index, kind) {
                    const key = this.key(index, kind);
                    if (this.images.has(key)) return Promise.resolve(this.images.get(key));
                    if (this.pending.has(key)) return this.pending.get(key);

                    const token = this.token;
                    const promise = new Promise((resolve) => {
                        const image = new Image();
                        image.decoding = "async";
                        image.onload = () => {
                            if (token !== this.token) {
                                resolve(null);
                                return;
                            }
                            this.images.set(key, image);
                            this.pending.delete(key);
                            resolve(image);
                        };
                        image.onerror = () => {
                            this.pending.delete(key);
                            resolve(null);
                        };
                        image.src = this.url(index, kind);
                    });
                    this.pending.set(key, promise);
                    return promise;
                }

                ensure(center, ahead) {
                    const start = Math.max(0, center - 1);
                    const end = Math.min(this.player.count - 1, center + ahead);
                    for (let i = start; i <= end; i++) {
                        this.load(i, "render");
                        if (this.player.mode !== "color") this.load(i, "mask");
                    }
                    for (const key of Array.from(this.images.keys())) {
                        const index = parseInt(key, 10);
                        if (index < center - 1 || index > center + ahead) this.images.delete(key);
                    }
                }

                dispose() {
                    this.token++;
                    this.images.clear();
                    this.pending.clear();
                }
            }

            class Player {
                constructor(options) {
                    this.root = document.querySelector(options.root);
                    this.mode = options.mode || "exposure";
                    this.scene = options.defaultScene;
                    this.preload = options.preload !== false;
                    this.autoPlay = options.autoPlay === true;
                    this.keyboard = options.keyboard === true;

                    this.renderCanvas = this.root.querySelector('[data-role="render"]');
                    this.secondaryRole = this.mode === "color" ? "source" : "mask";
                    this.maskCanvas = this.root.querySelector('[data-role="' + this.secondaryRole + '"]');
                    this.renderCtx = this.renderCanvas.getContext("2d");
                    this.maskCtx = this.maskCanvas.getContext("2d");
                    this.playBtn = this.root.querySelector('[data-role="play"]');
                    this.readout = this.root.querySelector('[data-role="readout"]');
                    this.readoutSub = this.root.querySelector('[data-role="readout-sub"]');
                    this.tabs = this.root.querySelector('[data-role="tabs"]');
                    this.controls = this.root.querySelector(".controls");
                    this.strip = this.root.querySelector('[data-role="filmstrip"]');
                    this.track = this.strip.querySelector(".film-track");
                    this.thumbsEl = this.strip.querySelector('[data-role="thumbs"]');
                    this.loading = this.root.querySelector('[data-role="loading"]');
                    this.loadingText = this.root.querySelector('[data-role="loading-text"]');
                    this.cycleMark = this.strip.querySelector(".cycle-mark");

                    this.count = 1;
                    this.index = 0;
                    this.aspect = 1.6;
                    this.token = 0;
                    this.playing = false;
                    this.raf = 0;
                    this.last = 0;
                    this.holdUntil = 0;
                    this.denominators = null;
                    this.multipliers = null;
                    this.offsets = null;
                    this.greens = null;
                    this.keyframes = [];
                    this.dragging = false;
                    this.store = new FrameStore(this);

                    this.loop = this.loop.bind(this);
                    this.fit = this.fit.bind(this);
                    this.layoutFilmstrip = this.layoutFilmstrip.bind(this);
                    this.onResize = () => {
                        this.fit();
                        this.layoutFilmstrip();
                    };
                    this.bind();

                    this.setScene(this.scene, { play: this.autoPlay });
                    this.fit();
                    window.addEventListener("resize", this.onResize);
                }

                /* ---------------------------------------------------------- */
                /* Events                                                     */
                /* ---------------------------------------------------------- */
                bind() {
                    this.playBtn.addEventListener("click", () => this.toggle());

                    if (this.tabs) {
                        this.tabs.addEventListener("click", (event) => {
                            const button = event.target.closest("[data-scene]");
                            if (!button || button.dataset.scene === this.scene) return;
                            const wasPlaying = this.playing;
                            this.setScene(button.dataset.scene, { play: wasPlaying });
                        });
                    }

                    this.strip.addEventListener("pointerdown", (event) => {
                        this.pause();
                        this.dragging = true;
                        this.strip.classList.add("is-dragging");
                        try {
                            this.strip.setPointerCapture(event.pointerId);
                        } catch (error) {
                            /* ignore */
                        }
                        this.seekFromEvent(event);
                        event.preventDefault();
                    });

                    this.strip.addEventListener("pointermove", (event) => {
                        if (!this.dragging) return;
                        this.seekFromEvent(event);
                        event.preventDefault();
                    });

                    const endDrag = (event) => {
                        if (!this.dragging) return;
                        this.dragging = false;
                        this.strip.classList.remove("is-dragging");
                        try {
                            this.strip.releasePointerCapture(event.pointerId);
                        } catch (error) {
                            /* ignore */
                        }
                    };
                    this.strip.addEventListener("pointerup", endDrag);
                    this.strip.addEventListener("pointercancel", endDrag);

                    this.strip.addEventListener("keydown", (event) => {
                        const keys = ["ArrowLeft", "ArrowRight", "Home", "End"];
                        if (keys.indexOf(event.key) === -1) return;
                        event.preventDefault();
                        event.stopPropagation();
                        this.pause();
                        if (event.key === "Home") this.setIndex(0);
                        else if (event.key === "End") this.setIndex(this.count - 1);
                        else {
                            const delta = event.key === "ArrowLeft" ? -1 : 1;
                            this.setIndex(clamp(this.index + delta, 0, this.count - 1));
                        }
                    });

                    if (this.keyboard) {
                        document.addEventListener("keydown", (event) => {
                            const target = event.target;
                            if (target instanceof Element && target.closest("input, textarea, select, button")) return;
                            if (target instanceof Element && target.closest(".filmstrip")) return;
                            if (event.code === "Space") {
                                event.preventDefault();
                                this.toggle();
                            } else if (event.code === "ArrowRight") {
                                event.preventDefault();
                                this.pause();
                                this.setIndex((this.index + 1) % this.count);
                            } else if (event.code === "ArrowLeft") {
                                event.preventDefault();
                                this.pause();
                                this.setIndex((this.index - 1 + this.count) % this.count);
                            }
                        });
                    }
                }

                seekFromEvent(event) {
                    const rect = this.track.getBoundingClientRect();
                    if (!rect.width) return;
                    const thumbWidth = rect.height * this.aspect;
                    const usable = Math.max(1, rect.width - thumbWidth);
                    const x = event.clientX - rect.left - thumbWidth / 2;
                    const position = clamp(x / usable, 0, 1);
                    const index = Math.round(position * (this.count - 1));
                    this.setIndex(index);
                }

                /* ---------------------------------------------------------- */
                /* Scene / frame                                              */
                /* ---------------------------------------------------------- */
                setScene(name, options) {
                    const playing = Boolean(options && options.play);
                    this.pause();
                    this.scene = name;
                    this.store.dispose();
                    this.store = new FrameStore(this);

                    const meta = FRAME_INDEX[name] || {};
                    this.count = meta.count || 1;
                    this.denominators = meta.denominators || null;
                    this.multipliers = meta.multipliers || null;
                    this.offsets = meta.offsets || null;
                    this.greens = meta.greens || null;

                    const width = meta.width || 1200;
                    const height = meta.height || 750;
                    this.aspect = width / height;
                    this.renderCanvas.width = width;
                    this.renderCanvas.height = height;
                    this.maskCanvas.width = width;
                    this.maskCanvas.height = height;
                    this.root.style.setProperty("--ar", String(this.aspect));
                    this.root.classList.toggle("is-square", Math.abs(this.aspect - 1) < 0.01);

                    this.strip.setAttribute("aria-valuemin", "0");
                    this.strip.setAttribute("aria-valuemax", String(this.count - 1));

                    this.index = 0;
                    this.updateCyclePosition();
                    this.layoutFilmstrip();
                    this.syncUI();

                    if (this.tabs) {
                        this.tabs.querySelectorAll("[data-scene]").forEach((button) => {
                            const active = button.dataset.scene === name;
                            button.classList.toggle("is-active", active);
                            button.setAttribute("aria-selected", String(active));
                        });
                    }

                    this.showLoading(true);
                    this.setIndex(0).then(() => {
                        if (playing) this.play();
                    });
                    this.fit();
                }

                updateCyclePosition() {
                    if (!this.cycleMark) return;
                    if (!this.denominators) {
                        this.cycleMark.style.display = "none";
                        return;
                    }
                    this.cycleMark.style.display = "";
                    let best = 0;
                    let bestDiff = Infinity;
                    this.denominators.forEach((denom, index) => {
                        const diff = Math.abs((1 / denom) * PWM_HZ - 1);
                        if (diff < bestDiff) {
                            bestDiff = diff;
                            best = index;
                        }
                    });
                    this.strip.style.setProperty("--cycle", (best / (this.count - 1)).toFixed(6));
                }

                async setIndex(index) {
                    this.index = clamp(index, 0, this.count - 1);
                    this.syncUI();

                    const token = ++this.token;
                    const needsSecondary = this.mode !== "color";
                    const [renderImage, secondaryImage] = await Promise.all([
                        this.store.load(this.index, "render"),
                        needsSecondary ? this.store.load(this.index, "mask") : Promise.resolve(null)
                    ]);
                    if (token !== this.token) return;

                    if (!renderImage || (needsSecondary && !secondaryImage)) {
                        this.showError();
                        return;
                    }

                    this.paint(renderImage, secondaryImage);
                    this.showLoading(false);
                    this.store.ensure(this.index, this.preload ? 10 : 2);
                }

                paint(renderImage, secondaryImage) {
                    this.renderCtx.imageSmoothingQuality = "high";
                    this.maskCtx.imageSmoothingQuality = "high";
                    this.renderCtx.drawImage(renderImage, 0, 0, this.renderCanvas.width, this.renderCanvas.height);
                    if (this.mode === "color") {
                        this.drawSource();
                    } else if (secondaryImage) {
                        this.maskCtx.drawImage(secondaryImage, 0, 0, this.maskCanvas.width, this.maskCanvas.height);
                    }
                }

                drawSource() {
                    const context = this.maskCtx;
                    const width = this.maskCanvas.width;
                    const height = this.maskCanvas.height;
                    const green = this.greens ? this.greens[this.index] : 0;
                    const gradient = context.createLinearGradient(0, 0, width, 0);
                    gradient.addColorStop(0, "#000000");
                    gradient.addColorStop(1, "rgb(255, " + Math.round(green) + ", 0)");
                    context.fillStyle = gradient;
                    context.fillRect(0, 0, width, height);
                }

                /* ---------------------------------------------------------- */
                /* Filmstrip layout                                           */
                /* ---------------------------------------------------------- */
                thumbLabel(index) {
                    if (this.mode === "exposure" && this.denominators) {
                        const multiplier = this.multipliers
                            ? this.multipliers[index]
                            : 10000 / this.denominators[index];
                        return "×" + (multiplier < 10 ? multiplier.toFixed(1) : Math.round(multiplier));
                    }
                    if (this.mode === "color" && this.greens) {
                        return "G " + Math.round(this.greens[index]);
                    }
                    if (this.mode === "chunk" && this.offsets) {
                        return fmtOffsetShort(this.offsets[index]);
                    }
                    return "";
                }

                layoutFilmstrip() {
                    if (!this.track || !this.controls) return;
                    const mobile = window.matchMedia("(max-width: 920px)").matches;
                    const style = window.getComputedStyle(this.strip);
                    let thumbHeight = parseFloat(style.getPropertyValue("--thumb-h"));
                    if (!thumbHeight) thumbHeight = mobile ? 44 : 62;
                    const thumbWidth = thumbHeight * this.aspect;

                    let available;
                    if (mobile) {
                        available = this.strip.clientWidth - TRACK_PAD;
                    } else {
                        const playWidth = this.playBtn.offsetWidth || 38;
                        const readoutWidth = this.readout.parentElement.offsetWidth || 160;
                        available = this.controls.clientWidth - playWidth - readoutWidth - 2 * ITEM_GAP - TRACK_PAD;
                    }
                    available = Math.max(thumbWidth + 1, available);

                    let count = Math.floor((available + THUMB_GAP) / (thumbWidth + THUMB_GAP));
                    count = Math.max(2, Math.min(this.count, count));
                    const trackWidth = count * thumbWidth + (count - 1) * THUMB_GAP;
                    this.track.style.width = trackWidth.toFixed(2) + "px";

                    const frames = [];
                    for (let i = 0; i < count; i++) {
                        frames.push(Math.round((i * (this.count - 1)) / (count - 1)));
                    }
                    this.keyframes = Array.from(new Set(frames));
                    this.buildFilmstrip();
                }

                buildFilmstrip() {
                    this.thumbsEl.innerHTML = "";
                    const total = Math.max(1, this.keyframes.length - 1);
                    this.keyframes.forEach((frame, index) => {
                        if (frame < 0 || frame >= this.count) return;
                        const position = (index / total).toFixed(6);

                        const image = document.createElement("img");
                        image.className = "film-thumb";
                        image.src = this.store.url(frame, "render");
                        image.alt = "";
                        image.draggable = false;
                        image.style.setProperty("--pos", position);

                        const label = document.createElement("span");
                        label.className = "film-label";
                        label.textContent = this.thumbLabel(frame);
                        label.style.setProperty("--pos", position);

                        this.thumbsEl.appendChild(image);
                        this.thumbsEl.appendChild(label);
                    });
                }

                /* ---------------------------------------------------------- */
                /* Playback                                                   */
                /* ---------------------------------------------------------- */
                toggle() {
                    if (this.playing) this.pause();
                    else this.play();
                }

                play() {
                    if (this.playing) return;
                    this.playing = true;
                    this.root.classList.add("is-playing");
                    this.playBtn.setAttribute("aria-label", "Pause");
                    this.last = 0;
                    this.holdUntil = 0;
                    this.raf = requestAnimationFrame(this.loop);
                }

                pause() {
                    this.playing = false;
                    this.root.classList.remove("is-playing");
                    this.playBtn.setAttribute("aria-label", "Play");
                    cancelAnimationFrame(this.raf);
                }

                loop(time) {
                    if (!this.playing) return;
                    this.raf = requestAnimationFrame(this.loop);

                    if (time < this.holdUntil) return;
                    if (!this.last) this.last = time - 1000 / FPS;
                    if (time - this.last < 1000 / FPS) return;

                    const next = (this.index + 1) % this.count;
                    const needsSecondary = this.mode !== "color";
                    const renderImage = this.store.get(next, "render");
                    const maskImage = needsSecondary ? this.store.get(next, "mask") : null;

                    if (!renderImage || (needsSecondary && !maskImage)) {
                        this.last = time;
                        this.store.ensure(next, this.preload ? 12 : 2);
                        return;
                    }

                    this.last = time;
                    this.index = next;
                    this.paint(renderImage, maskImage);
                    this.syncUI();
                    this.store.ensure(this.index, this.preload ? 10 : 2);

                    if (this.index === this.count - 1) this.holdUntil = time + HOLD_MS;
                }

                /* ---------------------------------------------------------- */
                /* UI                                                         */
                /* ---------------------------------------------------------- */
                syncUI() {
                    const position = this.count > 1 ? (this.index / (this.count - 1)) : 0;
                    this.strip.style.setProperty("--p", position.toFixed(6));
                    this.strip.setAttribute("aria-valuenow", String(this.index));

                    if (this.mode === "exposure" && this.denominators) {
                        const denom = this.denominators[this.index];
                        const seconds = 1 / denom;
                        const cycles = seconds * PWM_HZ;
                        const multiplier = this.multipliers
                            ? this.multipliers[this.index]
                            : 10000 / denom;
                        this.readout.textContent = "1/" + roundInt(denom) + " s";
                        this.readoutSub.textContent = "×" + multiplier.toFixed(1) + " · " + cycles.toFixed(2) + " PWM cycles";
                    } else if (this.mode === "color" && this.greens) {
                        this.readout.textContent = "G " + Math.round(this.greens[this.index]);
                        this.readoutSub.textContent = "fixed 1/2,000 s";
                    } else if (this.mode === "chunk" && this.offsets) {
                        this.readout.textContent = fmtOffset(this.offsets[this.index], 3);
                        this.readoutSub.textContent = "fixed 1/2,000 s";
                    }

                    this.strip.setAttribute("aria-valuetext", this.readout.textContent);
                }

                showLoading(on) {
                    if (!this.loading) return;
                    if (on && this.loadingText) this.loadingText.textContent = "loading…";
                    this.loading.classList.toggle("is-on", on);
                }

                showError() {
                    if (!this.loading) return;
                    this.loading.classList.add("is-on");
                    if (this.loadingText) this.loadingText.textContent = "frames not found";
                }

                fit() {
                    const panels = this.root.querySelector(".panels");
                    if (!panels) return;
                    if (window.matchMedia("(max-width: 920px)").matches) {
                        this.root.style.removeProperty("--panel-h");
                        return;
                    }
                    const height = (panels.clientWidth - 6) / 2 / 1.6;
                    this.root.style.setProperty("--panel-h", height.toFixed(2) + "px");
                }
            }

            /* -------------------------------------------------------------- */

            window.BRACE_PLAYER = Player;
        })();

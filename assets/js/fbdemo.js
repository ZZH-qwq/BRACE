/* BRACE project page: interactive blocks.
   Players are created only when their stage approaches the viewport, so the
   ~11 MB of frames are never touched before the reader scrolls to them. */

(function () {
    "use strict";

    var Player = window.BRACE_PLAYER;
    var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    /* Run init() the first time el comes within `margin` of the viewport.
       IntersectionObserver does the real work; a rect check after load keeps
       it working where observers never fire (old browsers, prerenderers). */
    var pending = [];

    function run(entry) {
        if (entry.done) return;
        entry.done = true;
        if (entry.io) entry.io.disconnect();
        entry.init();
    }

    function whenNear(el, margin, init) {
        if (!el) return;
        var entry = { el: el, margin: margin, init: init, done: false, io: null };
        pending.push(entry);

        if (!("IntersectionObserver" in window)) {
            run(entry);
            return;
        }
        entry.io = new IntersectionObserver(function (entries) {
            for (var i = 0; i < entries.length; i++) {
                if (entries[i].isIntersecting) {
                    run(entry);
                    return;
                }
            }
        }, { rootMargin: margin + " 0px" });
        entry.io.observe(el);
    }

    function checkPending() {
        var vh = window.innerHeight || 800;
        pending.forEach(function (entry) {
            if (entry.done) return;
            var rect = entry.el.getBoundingClientRect();
            if (rect.top < vh + entry.margin && rect.bottom > -entry.margin) run(entry);
        });
    }

    window.addEventListener("load", function () {
        setTimeout(checkPending, 350);
    });
    window.addEventListener("scroll", checkPending, { passive: true });

    /* ------------------------------------------------------------------ */
    /* Exposure sweep                                                     */
    /* ------------------------------------------------------------------ */
    var exposureStage = document.getElementById("fb-exposure");

    whenNear(exposureStage, "700px", function () {
        var exposure = new Player({
            root: "#fb-exposure",
            mode: "exposure",
            defaultScene: "anime",
            preload: true,
            autoPlay: false,
            keyboard: false
        });

        /* play while the stage is on screen, pause when it leaves; a manual
           pause wins over the automatic one */
        var userPaused = false;
        var playBtn = exposureStage.querySelector('[data-role="play"]');
        if (playBtn) {
            playBtn.addEventListener("click", function () {
                setTimeout(function () { userPaused = !exposure.playing; }, 0);
            });
        }

        if (!reduceMotion && "IntersectionObserver" in window) {
            var playObserver = new IntersectionObserver(function (entries) {
                entries.forEach(function (entry) {
                    if (entry.isIntersecting && entry.intersectionRatio > 0.4) {
                        if (!userPaused) exposure.play();
                    } else if (exposure.playing) {
                        exposure.pause();
                    }
                });
            }, { threshold: [0, 0.4, 0.75] });
            playObserver.observe(exposureStage);
        }

        /* space toggles playback while the filmstrip has focus */
        var strip = exposureStage.querySelector("[data-role='filmstrip']");
        if (strip) {
            strip.addEventListener("keydown", function (event) {
                if (event.code === "Space") {
                    event.preventDefault();
                    exposure.toggle();
                }
            });
        }
    });

    /* ------------------------------------------------------------------ */
    /* Complex FB: colour shift / jagged                                  */
    /* ------------------------------------------------------------------ */
    var complexBlock = document.querySelector(".fb-complex");

    whenNear(complexBlock, "700px", function () {
        var colorPlayer = new Player({
            root: "#fb-color",
            mode: "color",
            defaultScene: "color",
            preload: true,
            autoPlay: false,
            keyboard: false
        });

        var chunkPlayer = new Player({
            root: "#fb-chunk",
            mode: "chunk",
            defaultScene: "chunk",
            preload: true,
            autoPlay: false,
            keyboard: false
        });

        var fbTabs = document.querySelector("[data-role='fb-tabs']");
        var panes = {
            color: document.getElementById("fb-color"),
            chunk: document.getElementById("fb-chunk")
        };
        var players = { color: colorPlayer, chunk: chunkPlayer };

        if (!fbTabs) return;

        fbTabs.addEventListener("click", function (event) {
            var button = event.target.closest("[data-mode]");
            if (!button || button.classList.contains("is-active")) return;
            var mode = button.dataset.mode;

            colorPlayer.pause();
            chunkPlayer.pause();
            fbTabs.querySelectorAll("[data-mode]").forEach(function (tab) {
                var active = tab.dataset.mode === mode;
                tab.classList.toggle("is-active", active);
                tab.setAttribute("aria-selected", String(active));
            });
            Object.keys(panes).forEach(function (key) {
                panes[key].classList.toggle("is-active", key === mode);
            });
            requestAnimationFrame(function () {
                players[mode].fit();
                players[mode].layoutFilmstrip();
            });
        });
    });

    /* ------------------------------------------------------------------ */
    /* Before / after sliders (no frames involved)                        */
    /* ------------------------------------------------------------------ */
    document.querySelectorAll(".ba").forEach(function (ba) {
        var dragging = false;

        function set(ratio) {
            var clamped = Math.min(0.98, Math.max(0.02, ratio));
            ba.style.setProperty("--x", (clamped * 100).toFixed(2) + "%");
            ba.setAttribute("aria-valuenow", Math.round(clamped * 100));
        }

        function fromEvent(event) {
            var rect = ba.getBoundingClientRect();
            if (!rect.width) return;
            set((event.clientX - rect.left) / rect.width);
        }

        ba.addEventListener("pointerdown", function (event) {
            dragging = true;
            ba.setPointerCapture(event.pointerId);
            fromEvent(event);
            event.preventDefault();
        });
        ba.addEventListener("pointermove", function (event) {
            if (!dragging) return;
            fromEvent(event);
            event.preventDefault();
        });
        ["pointerup", "pointercancel"].forEach(function (type) {
            ba.addEventListener(type, function (event) {
                dragging = false;
                try { ba.releasePointerCapture(event.pointerId); } catch (e) { }
            });
        });

        ba.addEventListener("keydown", function (event) {
            var step = event.shiftKey ? 10 : 2;
            var current = parseFloat(ba.getAttribute("aria-valuenow") || "50") / 100;
            if (event.key === "ArrowLeft") { set(current - step / 100); event.preventDefault(); }
            if (event.key === "ArrowRight") { set(current + step / 100); event.preventDefault(); }
            if (event.key === "Home") { set(0.02); event.preventDefault(); }
            if (event.key === "End") { set(0.98); event.preventDefault(); }
        });
    });

    /* ------------------------------------------------------------------ */
    /* BibTeX copy                                                        */
    /* ------------------------------------------------------------------ */
    var copyBtn = document.getElementById("copy-bib");
    if (copyBtn) {
        copyBtn.addEventListener("click", function () {
            var text = document.getElementById("bib-code").textContent;
            var done = function () {
                var old = copyBtn.textContent;
                copyBtn.textContent = "Copied";
                setTimeout(function () { copyBtn.textContent = old; }, 1600);
            };
            if (navigator.clipboard) {
                navigator.clipboard.writeText(text).then(done, function () { });
            } else {
                var area = document.createElement("textarea");
                area.value = text;
                document.body.appendChild(area);
                area.select();
                try { document.execCommand("copy"); done(); } catch (e) { }
                document.body.removeChild(area);
            }
        });
    }
})();
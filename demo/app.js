/* Blackjack Vision guided demo. All data comes from demo/data.js (scripts/build_demo.py). */
(function () {
  "use strict";
  const D = window.DEMO_DATA;
  const $ = (id) => document.getElementById(id);
  const canvas = $("canvas");
  const ctx = canvas.getContext("2d");
  const VW = 960, VH = 600; // virtual canvas size
  const COLORS = { cyan: "#5adcff", blue: "#4a8cff", magenta: "#ff5ac8", green: "#5af0aa",
    amber: "#ffc85a", red: "#ff6478", text: "#e8f0ff", muted: "#8ea3cc" };
  const TRACK_COLORS = ["#5adcff", "#ff5ac8", "#5af0aa", "#ffc85a", "#b48cff", "#ff8c5a"];

  // ---------------------------------------------------------------- images
  const load = (src) => { const im = new Image(); im.src = src; return im; };
  const frames = D.frames.map((f) => load(f.src));
  const heroFrame = frames[D.hero.frame];
  const maskImg = load(D.hero.mask);
  const cardImg = load(D.hero.card);
  const [FW, FH] = D.frame_size;

  // ---------------------------------------------------------------- canvas helpers
  function fitCanvas() {
    const r = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(r.width * dpr));
    canvas.height = Math.max(1, Math.round(r.height * dpr));
    ctx.setTransform(canvas.width / VW, 0, 0, canvas.height / VH, 0, 0);
  }
  const ease = (x) => { x = Math.min(Math.max(x, 0), 1); return x * x * (3 - 2 * x); };
  function text(s, x, y, size, color, opts = {}) {
    ctx.font = `${opts.weight || 600} ${size}px ${opts.font || "Space Grotesk, Segoe UI, sans-serif"}`;
    ctx.fillStyle = color; ctx.textAlign = opts.align || "left"; ctx.textBaseline = opts.base || "alphabetic";
    ctx.fillText(s, x, y);
  }
  function quadPath(q, sx, sy, ox, oy) {
    ctx.beginPath();
    q.forEach((p, i) => { const x = ox + p[0] * sx, y = oy + p[1] * sy; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.closePath();
  }
  function glowStroke(color, width) {
    ctx.save(); ctx.shadowColor = color; ctx.shadowBlur = 14; ctx.strokeStyle = color; ctx.lineWidth = width;
    ctx.stroke(); ctx.restore();
  }
  function frameBox(scale, x, y) { return { x, y, w: FW * scale, h: FH * scale, s: scale }; }
  function drawImageBox(im, b) {
    if (im.complete && im.naturalWidth) ctx.drawImage(im, b.x, b.y, b.w, b.h);
    ctx.strokeStyle = "rgba(90,220,255,.25)"; ctx.lineWidth = 1; ctx.strokeRect(b.x, b.y, b.w, b.h);
  }
  function wordColor(word) {
    const h = (word * 0.61803398875 % 1) * 360;
    return `hsl(${h}, 85%, 62%)`;
  }
  function barcode(values, x, y, w, h, color) {
    let top = 0; for (const v of values) top = Math.max(top, v);
    const step = w / values.length;
    ctx.fillStyle = color;
    values.forEach((v, i) => { const bh = top ? (h * v) / top : 0; ctx.fillRect(x + i * step, y + h - bh, Math.max(step - 0.4, 0.6), bh); });
  }
  function label(s, x, y) { text(s, x, y, 13, COLORS.muted, { weight: 500, font: "JetBrains Mono, monospace" }); }

  // ---------------------------------------------------------------- playground (cards, count, strategy)
  const RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"];
  const SUITS = ["♠", "♥", "♦", "♣"];
  const value = (r) => (r === "A" ? 1 : ["10", "J", "Q", "K"].includes(r) ? 10 : Number(r));
  const hilo = (v) => (v >= 2 && v <= 6 ? 1 : v >= 7 && v <= 9 ? 0 : -1);
  const game = { decks: 6, seen: Array(11).fill(0), rc: 0, dealer: [], player: [], target: "player", suit: 0 };
  function full(v) { return game.decks * (v === 10 ? 16 : 4); }
  function remaining(v) { return Math.max(0, full(v) - game.seen[v]); }
  function remainingTotal() { let s = 0; for (let v = 1; v <= 10; v++) s += remaining(v); return s; }
  function trueCount() { return game.rc / Math.max(remainingTotal() / 52, D.hilo.min_decks_remaining); }
  function betUnits() { return Math.min(D.hilo.max_bet_units, Math.max(1, Math.floor(trueCount()) - 1)); }
  function edge() { return D.hilo.base_advantage + D.hilo.advantage_per_true_count * trueCount(); }
  function handInfo(cards) {
    const vals = cards.map((c) => value(c.rank));
    const hard = vals.reduce((a, b) => a + b, 0);
    const soft = vals.includes(1) && hard + 10 <= 21;
    return { vals, hard, soft, total: soft ? hard + 10 : hard };
  }
  /* Same key as hand_key() in scripts/build_demo.py. */
  function handKey(vals) {
    const hard = vals.reduce((a, b) => a + b, 0);
    const soft = vals.includes(1) && hard + 10 <= 21;
    const total = soft ? hard + 10 : hard;
    const first = vals.length === 2;
    if (first && vals[0] === vals[1]) return `pair:${vals[0]}`;
    return `${soft ? "soft" : "hard"}:${total}:${first ? 1 : 0}`;
  }
  function advice() {
    if (!game.dealer.length || game.player.length < 2) return null;
    const h = handInfo(game.player);
    if (h.total > 21) return "bust";
    const row = D.strategy[handKey(h.vals)];
    const up = value(game.dealer[0].rank);
    return row ? row[String(up === 1 ? 11 : up)] : (h.total >= 17 ? "stand" : "hit");
  }
  function bustIfHit() {
    const h = handInfo(game.player);
    if (h.soft || !game.player.length) return 0;
    const left = remainingTotal(); if (!left) return 0;
    let p = 0; for (let v = 1; v <= 10; v++) if (h.hard + v > 21) p += remaining(v);
    return p / left;
  }
  function deal(rank, to) {
    const v = value(rank);
    if (remaining(v) <= 0) return;
    const hand = to === "dealer" ? game.dealer : game.player;
    if (hand.length >= 6) return;
    hand.push({ rank, suit: SUITS[game.suit++ % 4] });
    game.seen[v] += 1; game.rc += hilo(v);
    if (to === "dealer" && game.dealer.length === 1 && game.player.length < 2) game.target = "player";
  }
  function randomRank() {
    const left = remainingTotal(); let r = Math.random() * left;
    for (let v = 1; v <= 10; v++) {
      r -= remaining(v);
      if (r < 0) return v === 1 ? "A" : v === 10 ? ["10", "J", "Q", "K"][Math.floor(Math.random() * 4)] : String(v);
    }
    return "2";
  }
  function newHand() { game.dealer = []; game.player = []; game.target = "player"; }
  function newShoe() { newHand(); game.seen = Array(11).fill(0); game.rc = 0; }
  function randomHand() {
    if (remainingTotal() < 15) newShoe();
    newHand(); deal(randomRank(), "player"); deal(randomRank(), "dealer"); deal(randomRank(), "player");
  }

  function renderPlay(root) {
    const h = handInfo(game.player);
    const a = advice();
    const advLabel = { hit: "HIT", stand: "STAND", double: "DOUBLE", split: "SPLIT", surrender: "SURRENDER", bust: "BUST" };
    const advColor = { hit: COLORS.amber, stand: COLORS.green, double: COLORS.cyan, split: COLORS.magenta, surrender: COLORS.red, bust: COLORS.red };
    const cardHtml = (c) => `<div class="pcard ${c.suit === "♥" || c.suit === "♦" ? "red" : ""}"><small>${c.rank}</small>${c.suit}<span class="hl">${hilo(value(c.rank)) > 0 ? "+1" : hilo(value(c.rank)) < 0 ? "−1" : "0"}</span></div>`;
    const slots = (cards, n) => cards.map(cardHtml).join("") + Array(Math.max(0, n - cards.length)).fill('<div class="slot"></div>').join("");
    const left = remainingTotal();
    let probs = []; for (let v = 1; v <= 10; v++) probs.push(left ? remaining(v) / left : 0);
    const top = Math.max(...probs, 0.0001);
    const tc = trueCount();
    root.innerHTML = `
      <div class="play">
        <div class="felt">
          <div class="zone-title dealer"><span>Dealer</span><span>${game.dealer.length ? "up card " + game.dealer[0].rank : "deal the up card"}</span></div>
          <div class="cards">${slots(game.dealer, 1)}</div>
          <div class="zone-title player"><span>Player</span><span>${game.player.length ? (h.soft ? "soft " : "") + h.total : "deal two cards"}</span></div>
          <div class="cards">${slots(game.player, 2)}</div>
          <div class="toggle" role="group" aria-label="Deal to">
            <button type="button" data-target="player" aria-pressed="${game.target === "player"}">Deal to player</button>
            <button type="button" data-target="dealer" aria-pressed="${game.target === "dealer"}">Deal to dealer</button>
          </div>
          <div class="picker">${RANKS.map((r) => `<button type="button" data-rank="${r}" aria-label="Deal ${r}">${r}</button>`).join("")}</div>
          <div class="toggle">
            <button type="button" data-act="random">Random hand</button>
            <button type="button" data-act="hand">New hand</button>
            <button type="button" data-act="shoe">New shoe</button>
            <button type="button" data-decks="1" aria-pressed="${game.decks === 1}">1 deck</button>
            <button type="button" data-decks="6" aria-pressed="${game.decks === 6}">6 decks</button>
          </div>
        </div>
        <div class="readout">
          <div class="advice"><div class="l">Advice</div>
            <div class="v" style="color:${a ? advColor[a] : COLORS.muted}">${a ? advLabel[a] : "—"}</div></div>
          <div class="stats">
            <div class="stat"><div class="l">Running count</div><div class="v">${game.rc > 0 ? "+" : ""}${game.rc}</div></div>
            <div class="stat"><div class="l">True count</div><div class="v">${tc > 0 ? "+" : ""}${tc.toFixed(2)}</div></div>
            <div class="stat"><div class="l">Next bet</div><div class="v">${betUnits()} u</div></div>
            <div class="stat"><div class="l">Bust if you hit</div><div class="v">${Math.round(bustIfHit() * 100)}%</div></div>
            <div class="stat"><div class="l">Player edge</div><div class="v">${(edge() * 100).toFixed(1)}%</div></div>
            <div class="stat"><div class="l">Cards seen</div><div class="v">${game.decks * 52 - left} / ${game.decks * 52}</div></div>
          </div>
          <div class="advice"><div class="l">Next card probability</div>
            <div class="bars">${probs.map((p, i) => `<div class="${i === 9 ? "ten" : ""}" style="height:${(100 * p) / top}%" title="${(100 * p).toFixed(1)}%"></div>`).join("")}</div>
            <div class="bar-labels">${["A", 2, 3, 4, 5, 6, 7, 8, 9, 10].map((x) => `<span>${x}</span>`).join("")}</div>
          </div>
        </div>
      </div>`;
    root.querySelectorAll("[data-rank]").forEach((b) => b.addEventListener("click", () => { deal(b.dataset.rank, game.target); renderPlay(root); }));
    root.querySelectorAll("[data-target]").forEach((b) => b.addEventListener("click", () => { game.target = b.dataset.target; renderPlay(root); }));
    root.querySelectorAll("[data-decks]").forEach((b) => b.addEventListener("click", () => { game.decks = Number(b.dataset.decks); newShoe(); renderPlay(root); }));
    root.querySelectorAll("[data-act]").forEach((b) => b.addEventListener("click", () => {
      ({ random: randomHand, hand: newHand, shoe: newShoe })[b.dataset.act](); renderPlay(root);
    }));
  }

  // ---------------------------------------------------------------- steps
  const H = D.hero;
  const R = D.results;
  const S = {}; // per-step toggles

  function drawFrameWithCards(index, b, opts = {}) {
    drawImageBox(frames[index], b);
    for (const c of D.frames[index].cards) {
      const col = TRACK_COLORS[(c.id - 1) % TRACK_COLORS.length];
      quadPath(c.quad, b.s, b.s, b.x, b.y); glowStroke(opts.color || col, 2.5);
      if (opts.ids) {
        const x = b.x + Math.min(...c.quad.map((p) => p[0])) * b.s, y = b.y + Math.min(...c.quad.map((p) => p[1])) * b.s;
        ctx.fillStyle = col; ctx.fillRect(x, y - 24, 46, 20);
        text(`#${c.id}`, x + 23, y - 9, 14, "#061026", { align: "center", weight: 700 });
      }
    }
  }

  const steps = [
    {
      chapter: "Overview", title: "Meet Blackjack Vision",
      chips: [["live", "15 fps"], ["vision", "classical CV"], ["camera", "Ray-Ban Meta"]],
      say: [
        "Hi! I'll walk you through <strong>Blackjack Vision</strong>: a blackjack assistant that runs on Ray-Ban Meta glasses.",
        "The glasses see the table, a PC recognises every card with <strong>classical computer vision</strong>, and the best move is spoken back through the glasses, in real time.",
        "Everything you'll see comes from <strong>real frames recorded with the glasses</strong> and the project's own code. Ready?",
      ],
      actions: [["Start the tour", () => go(1)], ["Jump to the playable table", () => go(9)]],
      draw(t) {
        const nodes = [["Glasses", "camera"], ["iPhone", "bridge"], ["Detect", "4 corners"], ["Straighten", "homography"],
          ["Recognise", "BoW + SVM"], ["Track", "Kalman"], ["Count", "Hi-Lo"], ["Advise", "voice + HUD"]];
        const y = 300, x0 = 80, dx = (VW - 160) / (nodes.length - 1);
        ctx.strokeStyle = "rgba(90,220,255,.25)"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(VW - 80, y); ctx.stroke();
        const p = (t * 0.35) % 1;
        const px = x0 + p * (VW - 160);
        const g = ctx.createRadialGradient(px, y, 0, px, y, 40); g.addColorStop(0, "rgba(90,220,255,.9)"); g.addColorStop(1, "rgba(90,220,255,0)");
        ctx.fillStyle = g; ctx.fillRect(px - 40, y - 40, 80, 80);
        nodes.forEach(([a, b], i) => {
          const x = x0 + i * dx, lit = Math.abs(px - x) < 40;
          ctx.beginPath(); ctx.arc(x, y, lit ? 16 : 12, 0, Math.PI * 2);
          ctx.fillStyle = lit ? COLORS.cyan : "#0c1a42"; ctx.fill(); glowStroke(COLORS.cyan, 2);
          text(a, x, y - 34, 18, COLORS.text, { align: "center" });
          text(b, x, y + 44, 13, COLORS.muted, { align: "center", weight: 500, font: "JetBrains Mono, monospace" });
        });
        text("From the glasses to the decision", VW / 2, 150, 34, COLORS.text, { align: "center", weight: 700 });
        text("one card at a time, at the 15 fps of the stream", VW / 2, 188, 18, COLORS.muted, { align: "center", weight: 500, font: "Inter, sans-serif" });
      },
    },
    {
      chapter: "1 · Acquisition", title: "What the glasses see",
      chips: [["live", "720×1280 @ 15 fps"], ["clip", "360×640"], ["link", "JPEG over Wi-Fi"]],
      say: [
        "This is the player's own point of view. An iPhone app receives the video from the glasses over Bluetooth and forwards every frame to a PC over Wi-Fi. The phone does no vision at all.",
        "Two things make this hard: the table is seen <strong>at an angle</strong>, and the camera <strong>moves with the head</strong>. Every step that follows has to cope with both.",
      ],
      actions: [["Pause / play", () => { S.pause = !S.pause; }]],
      draw(t) {
        const i = S.pause ? S.frameAt || 0 : Math.floor(t * 5) % frames.length;
        S.frameAt = i;
        const b = frameBox(1.45, 110, 10);
        drawImageBox(frames[i], b);
        text("REAL GLASSES FOOTAGE", 700, 230, 15, COLORS.cyan, { weight: 600, font: "Inter, sans-serif" });
        text(`frame ${String(i + 1).padStart(2, "0")} / ${frames.length}`, 700, 262, 26, COLORS.text);
        label("cropped to the table", 700, 292);
        label("(no people in the shot)", 700, 312);
      },
    },
    {
      chapter: "2 · Image processing", title: "Finding every card",
      chips: [["", "whiteness + Otsu"], ["", "morphology"], ["", "contours → 4 corners"], ["c =", String(H.foreshortening)]],
      say: [
        "First, find every card and its <strong>four corners</strong>. Cards are white on a coloured mat, so a whiteness channel is thresholded with <strong>Otsu</strong>, cleaned with <strong>morphology</strong> and turned into <strong>contours</strong>.",
        `Each contour must simplify to a 4-corner polygon shaped like a card. The glasses squash the table vertically, so the detector estimates that squash every frame (here <span class="k">c = ${H.foreshortening}</span>) before checking the 88:63 shape. That took detection from <strong>${R.detection_before}</strong> to <strong>${R.detection_after}</strong> cards out of 12.`,
      ],
      actions: [["Show / hide the mask", () => { S.mask = !S.mask; }]],
      draw(t) {
        const b = frameBox(1.45, 110, 10);
        drawImageBox(heroFrame, b);
        if (S.mask && maskImg.complete) { ctx.globalAlpha = 0.75; ctx.drawImage(maskImg, b.x, b.y, b.w, b.h); ctx.globalAlpha = 1; }
        const k = ease((t % 4) / 1.5);
        for (const c of D.frames[H.frame].cards) {
          quadPath(c.quad, b.s, b.s, b.x, b.y); ctx.save(); ctx.setLineDash([600 * k, 600]); glowStroke(COLORS.cyan, 3); ctx.restore();
          if (k > 0.95) c.quad.forEach((p) => { ctx.beginPath(); ctx.arc(b.x + p[0] * b.s, b.y + p[1] * b.s, 5, 0, Math.PI * 2); ctx.fillStyle = COLORS.amber; ctx.fill(); });
        }
        text(`${D.frames[H.frame].cards.length} cards found`, 700, 240, 28, COLORS.text);
        label(S.mask ? "showing the binary mask" : "tap “Show the mask”", 700, 270);
        label("amber dots = refined corners", 700, 292);
      },
    },
    {
      chapter: "3 · Geometry", title: "Straightening with a homography",
      chips: [["", "homography"], ["", "4 point pairs · 8 DOF"], ["", "200×300 px"]],
      say: [
        "With four corners, a <strong>homography</strong> maps the card onto a flat 200×300 rectangle. Four exact point pairs give a unique solution, so no RANSAC is needed here.",
        "After this, every card looks the same: <strong>upright, front-on and the same size</strong>, wherever it lay on the table.",
      ],
      draw(t) {
        const b = frameBox(1.2, 40, 60);
        drawImageBox(heroFrame, b);
        const loop = t % 5;
        const target = [[600, 90], [880, 90], [880, 510], [600, 510]];
        const src = H.quad.map((p) => [b.x + p[0] * b.s, b.y + p[1] * b.s]);
        const k = ease((loop - 0.8) / 1.4);
        const cur = src.map((p, i) => [p[0] + (target[i][0] - p[0]) * k, p[1] + (target[i][1] - p[1]) * k]);
        quadPath(src, 1, 1, 0, 0); glowStroke(COLORS.amber, 3);
        if (loop > 2.1 && cardImg.complete) { ctx.globalAlpha = ease((loop - 2.1) / 0.6); ctx.drawImage(cardImg, 600, 90, 280, 420); ctx.globalAlpha = 1; }
        quadPath(cur, 1, 1, 0, 0); glowStroke(COLORS.cyan, 3);
        text("H", 548, 315, 34, COLORS.cyan, { align: "center", weight: 700 });
      },
    },
    {
      chapter: "4 · Features", title: "Describing the card with SIFT",
      chips: [["", "dense SIFT"], ["", `${H.descriptor_size}-d descriptors`], ["", `${H.points.length} per card`]],
      say: [
        `To read the rank, the card is described with <strong>SIFT</strong> on a dense grid every 8 px: <strong>${H.points.length}</strong> descriptors, each a ${H.descriptor_size}-number histogram of gradients.`,
        "A dense grid gives every card the same number of descriptors, even an almost blank ace.",
      ],
      draw(t) { drawCardPoints(t, false); },
    },
    {
      chapter: "4 · Features", title: "Visual words",
      chips: [["", "k-means"], ["K =", String(H.vocabulary)], ["", `${H.used_words} words on this card`]],
      say: [
        `A vocabulary of <strong>${H.vocabulary} visual words</strong> was learned with k-means. Each descriptor becomes its nearest word: the colours you see.`,
        `This card uses <strong>${H.used_words}</strong> of the ${H.vocabulary} words.`,
      ],
      draw(t) { drawCardPoints(t, true); },
    },
    {
      chapter: "4 · Features", title: "Keeping the layout: spatial pyramid",
      chips: [["", "1 + 4 + 16 cells"], ["", `${H.dimension.toLocaleString("en")} values`]],
      say: [
        "A plain bag of words forgets <em>where</em> each word is, and a 3 and a 4 of spades use the same words.",
        `The <strong>spatial pyramid</strong> counts words in the whole card, its 4 quadrants and its 16 sub-quadrants: 21 × ${H.vocabulary} = <strong>${H.dimension.toLocaleString("en")}</strong> values that keep the layout of the pips.`,
      ],
      draw(t) {
        const levels = [1, 2, 4];
        const show = Math.min(2, Math.floor((t % 6) / 1.6));
        const x = 110, y = 60, w = 300, h = 450;
        if (cardImg.complete) ctx.drawImage(cardImg, x, y, w, h);
        H.points.forEach((p, i) => { ctx.fillStyle = wordColor(H.words[i]); ctx.globalAlpha = 0.55; ctx.fillRect(x + p[0] * 1.5 - 2, y + p[1] * 1.5 - 2, 4, 4); });
        ctx.globalAlpha = 1;
        const side = levels[show];
        ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
        for (let k = 1; k < side; k++) {
          ctx.beginPath(); ctx.moveTo(x + (w * k) / side, y); ctx.lineTo(x + (w * k) / side, y + h); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(x, y + (h * k) / side); ctx.lineTo(x + w, y + (h * k) / side); ctx.stroke();
        }
        levels.forEach((lv, i) => {
          const yy = 110 + i * 150, on = i <= show;
          ctx.globalAlpha = on ? 1 : 0.25;
          text(`${lv}×${lv} · ${lv * lv} cell${lv > 1 ? "s" : ""}`, 480, yy, 18, COLORS.text);
          barcode(H.pyramid[i], 480, yy + 14, 400, 80, i === show ? COLORS.amber : COLORS.blue);
          ctx.globalAlpha = 1;
        });
      },
    },
    {
      chapter: "5 · Classification", title: "The SVM reads the rank",
      chips: [["", "SVM · χ² kernel"], ["rank", `${R.recognisers[0].rank}%`]],
      say: [
        `An <strong>SVM with a χ² kernel</strong>, a kernel made for histograms, reads the rank. On 523 held-out cards recorded with the glasses it gets the rank right <strong>${R.recognisers[0].rank}%</strong> of the time.`,
        "The suit is harder under warm light, so the live system can take it from a pretrained embedding network. The rank, the part that decides the game, always comes from the classical pipeline.",
      ],
      draw(t) {
        if (cardImg.complete) ctx.drawImage(cardImg, 40, 40, 150, 225);
        barcode(H.pyramid[2], 220, 100, 260, 110, COLORS.blue);
        label(`${H.dimension.toLocaleString("en")} values`, 220, 236);
        const a = ease(t / 0.8);
        ctx.strokeStyle = COLORS.text; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(500, 155); ctx.lineTo(500 + 60 * a, 155); ctx.stroke();
        if (t > 0.5) { ctx.beginPath(); ctx.roundRect(580, 100, 150, 110, 16); glowStroke(COLORS.cyan, 3); text("SVM", 655, 167, 34, COLORS.text, { align: "center", weight: 700 }); }
        if (t > 1.1) text("RANK  2", 760, 170, 40, COLORS.amber, { weight: 700 });
      },
      html(root) {
        const rows = R.recognisers.map((r, i) => `<tr class="${i === 2 ? "best" : ""}"><td>${r.name}</td><td class="n">${r.rank}%</td><td class="n">${r.suit}%</td><td class="n">${r.card}%</td></tr>`).join("");
        root.innerHTML = `<div class="pane" style="position:absolute;left:0;right:0;bottom:0">
          <table class="results"><thead><tr><th>Recogniser (523 held-out glasses crops)</th><th style="text-align:right">Rank</th><th style="text-align:right">Suit</th><th style="text-align:right">Card</th></tr></thead><tbody>${rows}</tbody></table></div>`;
      },
    },
    {
      chapter: "6 · Tracking", title: "Following each card",
      chips: [["", "Kalman filter"], ["", "Hungarian matching"], ["", "camera-motion compensation"]],
      say: [
        "Recognising every card in every frame would be slow and noisy. Instead each card gets a <strong>Kalman filter</strong> and an ID that sticks, and detections are matched to predictions with the <strong>Hungarian algorithm</strong>.",
        "Before predicting, the motion of the whole image is measured (Shi-Tomasi corners, Lucas-Kanade flow and RANSAC), so a head turn doesn't lose the cards. Each card is then recognised <strong>once</strong>, from its sharpest views.",
      ],
      actions: [["Pause / play", () => { S.pause = !S.pause; }]],
      draw(t) {
        const i = S.pause ? S.frameAt || 0 : Math.floor(t * 4) % frames.length;
        S.frameAt = i;
        const b = frameBox(1.45, 110, 10);
        drawFrameWithCards(i, b, { ids: true });
        text("IDS FROM THE REAL TRACKER", 700, 230, 15, COLORS.cyan, { weight: 600, font: "Inter, sans-serif" });
        text(`frame ${String(i + 1).padStart(2, "0")} / ${frames.length}`, 700, 262, 26, COLORS.text);
        label(`${D.frames[i].cards.length} card${D.frames[i].cards.length === 1 ? "" : "s"} tracked`, 700, 292);
      },
    },
    {
      chapter: "7 · The game", title: "Your turn: play a hand",
      chips: [["", "basic strategy"], ["", "Hi-Lo count"]], tall: true,
      say: [
        "Now you're the player. Deal the dealer's up card and your cards from the picker: the <strong>advice</strong>, the <strong>running and true count</strong>, your next bet and the chance of busting update instantly.",
        "The decisions come from the project's basic-strategy tables (6 decks, dealer stands on soft 17), exported straight from the Python code.",
      ],
      actions: [["Deal a random hand", () => { randomHand(); renderPlay($("overlay")); }], ["New shoe", () => { newShoe(); renderPlay($("overlay")); }]],
      html: renderPlay,
    },
    {
      chapter: "Results", title: "The whole loop, measured", tall: true,
      chips: [],
      say: [
        "That's the loop: glasses → detection → homography → bag of words + SVM → tracking → count and strategy → voice, at the 15 fps of the stream.",
        "Want to dig in? The repository has the code, the tests and the write-ups. Thanks for taking the tour!",
      ],
      actions: [["Restart the tour", () => go(0)]],
      html(root) {
        root.innerHTML = `<div class="pane">
          <div class="tiles">
            <div class="tile"><div class="v">${R.stream_fps} fps</div><div class="l">live stream from the glasses, 720×1280</div></div>
            <div class="tile"><div class="v">${R.frame_ms} ms</div><div class="l">per frame on a laptop CPU (${R.detection_ms} ms detection)</div></div>
            <div class="tile"><div class="v">${R.detection_after}/12</div><div class="l">cards found per frame (from ${R.detection_before})</div></div>
            <div class="tile"><div class="v">${R.recognisers[0].rank}%</div><div class="l">rank accuracy, classical pipeline</div></div>
            <div class="tile"><div class="v">${R.recognisers[2].card}%</div><div class="l">cards fully right, hybrid recogniser</div></div>
            <div class="tile"><div class="v">${R.calibration_rms} px</div><div class="l">calibration RMS (Zhang)</div></div>
          </div>
          <div class="run">git clone https://github.com/JoseHerreraO/blackjack-computer-vision
pip install -e .
python scripts/dashboard_demo.py      # live dashboard with simulated rounds</div>
        </div>`;
      },
    },
  ];

  function drawCardPoints(t, words) {
    const x = 160, y = 40, s = 1.75, w = 200 * s, h = 300 * s;
    if (cardImg.complete) ctx.drawImage(cardImg, x, y, w, h);
    const shown = words ? H.points.length : Math.floor(H.points.length * ease(t / 2.4));
    const mix = words ? ease(t / 1.2) : 0;
    for (let i = 0; i < shown; i++) {
      const p = H.points[i];
      ctx.beginPath(); ctx.arc(x + p[0] * s, y + p[1] * s, words ? 3.2 : 2.6, 0, Math.PI * 2);
      ctx.fillStyle = mix > 0 ? wordColor(H.words[i]) : COLORS.amber;
      ctx.globalAlpha = words ? 0.3 + 0.35 * mix : 0.9; ctx.fill();
    }
    ctx.globalAlpha = 1;
    if (words) {
      text(String(H.vocabulary), 600, 260, 96, COLORS.amber, { weight: 700 });
      text("visual words", 600, 300, 22, COLORS.text);
      label(`${H.used_words} on this card`, 600, 330);
    } else {
      text(String(shown), 600, 260, 96, COLORS.amber, { weight: 700 });
      text("SIFT descriptors", 600, 300, 22, COLORS.text);
      label("one every 8 px", 600, 330);
    }
  }

  // ---------------------------------------------------------------- guide + navigation
  let current = 0, startedAt = performance.now(), typingTimer = null;
  const rail = $("rail");
  steps.forEach((s, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.title = s.title; b.setAttribute("aria-label", `Step ${i + 1}: ${s.title}`);
    b.addEventListener("click", () => go(i));
    rail.appendChild(b);
  });

  function say(lines) {
    const box = $("messages");
    box.innerHTML = "";
    clearTimeout(typingTimer);
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let i = 0;
    const nextLine = () => {
      if (i >= lines.length) return;
      const typing = document.createElement("div");
      typing.className = "msg typing"; typing.innerHTML = "<i></i><i></i><i></i>";
      box.appendChild(typing); box.scrollTop = box.scrollHeight;
      typingTimer = setTimeout(() => {
        typing.className = "msg"; typing.innerHTML = lines[i++];
        box.scrollTop = box.scrollHeight;
        typingTimer = setTimeout(nextLine, reduce ? 0 : 450);
      }, reduce ? 0 : 650);
    };
    nextLine();
  }

  function go(i) {
    current = Math.max(0, Math.min(steps.length - 1, i));
    const s = steps[current];
    Object.keys(S).forEach((k) => delete S[k]);
    $("chapter").textContent = s.chapter;
    $("title").textContent = s.title;
    $("chips").innerHTML = s.chips.map(([k, v]) => `<span class="chip">${k ? `<b>${k}</b> ` : ""}${v}</span>`).join("");
    $("stepCount").textContent = `${current + 1} / ${steps.length}`;
    [...rail.children].forEach((b, j) => {
      b.toggleAttribute("aria-current", j === current); if (j === current) b.setAttribute("aria-current", "step");
      b.classList.toggle("done", j < current);
    });
    const overlay = $("overlay");
    overlay.innerHTML = "";
    $("screen").classList.toggle("tall", !!s.tall);
    if (s.html) s.html(overlay);
    const actions = $("actions");
    actions.innerHTML = "";
    (s.actions || []).forEach(([text, fn]) => {
      const b = document.createElement("button"); b.type = "button"; b.textContent = text;
      b.addEventListener("click", () => {
        const echo = document.createElement("div"); echo.className = "msg user"; echo.textContent = text;
        $("messages").appendChild(echo); $("messages").scrollTop = $("messages").scrollHeight;
        fn();
      });
      actions.appendChild(b);
    });
    $("back").disabled = current === 0;
    $("next").textContent = current === steps.length - 1 ? "Start over ↺" : "Next →";
    say(s.say);
    startedAt = performance.now();
    try { history.replaceState(null, "", `#step-${current + 1}`); } catch (e) { /* file:// */ }
  }

  $("next").addEventListener("click", () => go(current === steps.length - 1 ? 0 : current + 1));
  $("back").addEventListener("click", () => go(current - 1));
  document.addEventListener("keydown", (e) => {
    if (e.target.closest && e.target.closest("button, input, textarea")) return;
    if (e.key === "ArrowRight") go(current + 1);
    if (e.key === "ArrowLeft") go(current - 1);
  });

  function loop(now) {
    fitCanvas();
    ctx.clearRect(0, 0, VW, VH);
    const s = steps[current];
    if (s.draw && !s.tall) s.draw((now - startedAt) / 1000);
    requestAnimationFrame(loop);
  }
  window.addEventListener("resize", fitCanvas);
  const start = Number((location.hash.match(/step-(\d+)/) || [])[1]) || 1;
  go(start - 1);
  requestAnimationFrame(loop);
})();

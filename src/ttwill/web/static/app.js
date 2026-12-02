(() => {
  const state = {
    sessionId: null,
    data: null,
    sending: false,
  };

  const $ = (id) => document.getElementById(id);

  async function api(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(body.detail || `请求失败 (${res.status})`);
    }
    return body;
  }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderRichText(str) {
    return esc(str).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  }

  function statusPill(status) {
    const map = {
      done: "pill-green",
      delivered: "pill-green",
      pending: "pill-accent",
      pending_confirm: "pill-warn",
      waiting_info: "pill-warn",
      cancelled: "pill-muted",
      failed: "pill-red",
      "return requested": "pill-warn",
      "exchange requested": "pill-warn",
    };
    return `<span class="pill ${map[status] || "pill-muted"}">${esc(status)}</span>`;
  }

  function renderUser() {
    const u = state.data?.user;
    if (!u) {
      $("active-user-pill").textContent = "未登录买家";
      $("user-summary").classList.add("hidden");
      $("chat-input").disabled = true;
      $("btn-send").disabled = true;
      return;
    }
    const fullName = `${u.name.last_name}${u.name.first_name}`;
    $("active-user-pill").textContent = `${fullName} · ${u.email}`;
    const pms = Object.entries(u.payment_methods || {})
      .map(([id, pm]) => {
        if (pm.source === "gift_card") return `礼品卡(¥${Number(pm.balance).toFixed(2)})`;
        if (pm.source === "credit_card") return `信用卡(*${pm.last_four})`;
        return "PayPal";
      })
      .join(" / ");
    $("user-summary").innerHTML = `
      <div><strong>${esc(fullName)}</strong> · ${esc(u.address.city)} ${esc(u.address.address1)} ${esc(u.address.address2)}</div>
      <div class="row mt-6">
        <span class="hint-text" style="flex:1;overflow:hidden;text-overflow:ellipsis;">邮箱：<code>${esc(u.email)}</code></span>
        <button id="btn-copy-email" type="button" class="btn btn-secondary btn-sm">复制邮箱</button>
      </div>
      <div class="hint-text mt-6">支付方式：${esc(pms)}</div>
      <div class="hint-text">当前会话已自动验证身份，可直接与客服对话</div>
    `;
    $("btn-copy-email").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(u.email);
        $("btn-copy-email").textContent = "已复制";
        setTimeout(() => {
          const btn = $("btn-copy-email");
          if (btn) btn.textContent = "复制邮箱";
        }, 1200);
      } catch {
        window.prompt("请复制买家邮箱：", u.email);
      }
    });
    $("user-summary").classList.remove("hidden");
    $("chat-input").disabled = false;
    $("btn-send").disabled = false;
  }

  function renderOrders() {
    const orders = state.data?.orders || [];
    const el = $("orders-list");
    if (!orders.length) {
      el.innerHTML = `<div class="empty-hint">暂无订单</div>`;
      return;
    }
    el.innerHTML = orders
      .map((o) => {
        const itemsText = (o.items || [])
          .map((it) => `${esc(it.name)}（¥${Number(it.price).toFixed(2)}）`)
          .join("、");
        const canDeliver = ["pending", "pending (item modified)", "processed"].includes(o.status);
        return `
          <div class="item-card">
            <div class="item-card-head">
              <strong>${esc(o.order_id)}</strong>
              ${statusPill(o.status)}
            </div>
            <div>${itemsText}</div>
            <div class="hint-text">${esc(o.address.city)} ${esc(o.address.address1)} ${esc(o.address.address2)}</div>
            <div class="item-card-actions">
              ${canDeliver ? `<button class="btn btn-success btn-sm" data-deliver="${esc(o.order_id)}">模拟发货签收</button>` : ""}
              <button class="btn btn-secondary btn-sm" data-ask-order="${esc(o.order_id)}">问客服此单</button>
            </div>
          </div>
        `;
      })
      .join("");

    el.querySelectorAll("[data-deliver]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const oid = btn.dataset.deliver;
        try {
          const res = await api(
            `/api/demo/orders/${encodeURIComponent(oid)}/deliver?session_id=${encodeURIComponent(state.sessionId)}`,
            { method: "POST" }
          );
          if (res.state) {
            state.data = res.state;
            renderAll();
          }
        } catch (err) {
          alert(err.message);
        }
      });
    });

    el.querySelectorAll("[data-ask-order]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("chat-input").value = `帮我查一下订单 ${btn.dataset.askOrder} 的详情和可办理操作。`;
        $("chat-input").focus();
      });
    });
  }

  function renderProfile() {
    const prefs = state.data?.profile?.preferences || [];
    const el = $("profile-list");
    if (!prefs.length) {
      el.innerHTML = `<div class="empty-hint">暂无长期偏好记录（可点击上方“一键注入示例画像”快速体验）</div>`;
      return;
    }
    el.innerHTML = prefs
      .map(
        (p) => `
        <div class="pref-chip ${esc(p.polarity)}">
          <div>
            <div>
              <strong>${esc(p.category)}</strong> · ${esc(p.attribute)} =
              <strong>${p.polarity === "prefer" ? "偏好" : "避开"} ${esc(p.value)}</strong>
              <span class="pill pill-muted">${esc(p.source)} · ${esc(p.scope)}</span>
            </div>
            <div class="pref-evidence">依据：${esc(p.evidence)}</div>
          </div>
          <button class="icon-del" title="删除偏好"
            data-del-cat="${esc(p.category)}"
            data-del-attr="${esc(p.attribute)}"
            data-del-val="${esc(p.value)}">×</button>
        </div>
      `
      )
      .join("");

    el.querySelectorAll(".icon-del").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!state.sessionId) return;
        try {
          state.data = await api(`/api/session/${encodeURIComponent(state.sessionId)}/profile`, {
            method: "POST",
            body: JSON.stringify({
              category: btn.dataset.delCat,
              attribute: btn.dataset.delAttr,
              value: btn.dataset.delVal,
              evidence: "用户在演示面板删除该偏好",
              remove: true,
            }),
          });
          renderAll();
          await loadProducts();
        } catch (err) {
          alert(err.message);
        }
      });
    });
  }

  function renderChat() {
    const stream = $("chat-stream");
    const msgs = state.data?.messages || [];
    if (!msgs.length) return;
    const latestIdx = msgs.length - 1;
    stream.innerHTML = msgs
      .map((m, idx) => {
        if (m.role === "user") {
          return `<div class="msg-row user"><div class="bubble">${esc(m.content)}</div></div>`;
        }
        const cards = m.displayed || [];
        const isLatest = idx === latestIdx;
        const cardsHtml = cards
          .map(
            (card) => `
            <div class="confirm-card">
              <div class="confirm-card-title">代码权威确认卡片 · ${esc(card.operation_id.slice(0, 10))}</div>
              <div class="confirm-card-body">${esc(card.content)}</div>
              ${
                isLatest
                  ? `<div class="confirm-card-actions">
                      <button class="btn btn-success btn-sm" data-quick-send="确认办理以上卡片内容。">确认办理</button>
                      <button class="btn btn-secondary btn-sm" data-quick-send="先别提交，我想修改一下方案。">我要修改</button>
                    </div>`
                  : ""
              }
            </div>
          `
          )
          .join("");
        let bodyText = m.content || "";
        if (cards.length) {
          for (const card of cards) {
            if (card.content) bodyText = bodyText.replace(card.content, "");
          }
          bodyText = bodyText
            .replace(/请确认以上操作；多项可指明具体操作，或明确回复“全部确认”。?/g, "")
            .replace(/\n{3,}/g, "\n\n")
            .trim();
        }
        return `
          <div class="msg-row assistant">
            ${bodyText ? `<div class="bubble">${renderRichText(bodyText)}</div>` : ""}
            ${cardsHtml}
          </div>
        `;
      })
      .join("");

    stream.querySelectorAll("[data-quick-send]").forEach((btn) => {
      btn.addEventListener("click", () => sendMessage(btn.dataset.quickSend));
    });
    stream.scrollTop = stream.scrollHeight;
  }

  function renderInspector() {
    const usage = state.data?.usage || {};
    $("m-input").textContent = (usage.input_tokens || 0).toLocaleString();
    $("m-cache").textContent = `${((usage.cache_hit_rate || 0) * 100).toFixed(1)}%`;
    $("m-output").textContent = (usage.output_tokens || 0).toLocaleString();
    $("m-calls").textContent = usage.calls || 0;
    $("cost-badge").textContent = `¥${Number(usage.cost_cny || 0).toFixed(4)}`;

    const tasks = state.data?.tasks || [];
    $("task-count").textContent = `${tasks.length} 项`;
    $("tasks-list").innerHTML = tasks.length
      ? tasks
          .map(
            (t) => `
          <div class="event-row">
            <div class="event-head">
              <span>${esc(t.action)} ${t.order_id ? `(${esc(t.order_id)})` : ""}</span>
              ${statusPill(t.status)}
            </div>
            <div class="event-meta">能力: ${esc(t.capability)} · rev ${t.revision}${t.missing?.length ? ` · 缺: ${esc(t.missing.join("、"))}` : ""}</div>
            ${t.reason ? `<div class="event-meta">说明: ${esc(t.reason)}</div>` : ""}
          </div>
        `
          )
          .join("")
      : `<div class="empty-hint">当前无任务</div>`;

    const events = (state.data?.events || []).slice().reverse();
    $("event-count").textContent = `${events.length} 条`;
    $("events-list").innerHTML = events.length
      ? events
          .map((e) => {
            const cls =
              e.status === "blocked" || e.allowed === false
                ? "blocked"
                : e.kind === "confirmation"
                ? "confirm"
                : e.kind === "verification"
                ? "verify"
                : "";
            const rawDetail =
              e.reason ||
              (e.decisions ? JSON.stringify(e.decisions) : "") ||
              (e.capability ? `capability=${e.capability}` : "");
            const detail =
              rawDetail.length > 110 ? `${rawDetail.slice(0, 110)}…` : rawDetail;
            return `
              <div class="event-row ${cls}">
                <div class="event-head">
                  <span>[${esc(e.kind)}] ${esc(e.name)}</span>
                  <span>${esc(e.status)} · ${e.duration_ms}ms</span>
                </div>
                ${detail ? `<div class="event-meta">${esc(detail)}</div>` : ""}
              </div>
            `;
          })
          .join("")
      : `<div class="empty-hint">发送消息后实时展示执行轨迹</div>`;
  }

  function renderAll() {
    renderUser();
    renderOrders();
    renderProfile();
    renderChat();
    renderInspector();
  }

  async function loadPresetUsers() {
    const params = new URLSearchParams({ limit: "40" });
    const segment = $("user-segment")?.value || "all";
    const city = $("user-city")?.value || "";
    if (segment !== "all") params.set("segment", segment);
    if (city) params.set("city", city);
    const res = await api(`/api/demo/users?${params.toString()}`);

    const citySel = $("user-city");
    if (citySel && citySel.options.length <= 1 && res.cities) {
      res.cities.forEach((c) => {
        const opt = document.createElement("option");
        opt.value = c;
        opt.textContent = c;
        citySel.appendChild(opt);
      });
    }

    const sel = $("preset-users");
    const total = res.total_users ?? res.users.length;
    const matched = res.matched_users ?? res.users.length;
    $("users-total-hint").textContent =
      segment !== "all" || city
        ? `匹配 ${matched} 位（展示 ${res.users.length}）`
        : `展示 ${res.users.length} / 共 ${total} 位`;
    sel.innerHTML = res.users.length
      ? res.users
          .map(
            (u) =>
              `<option value="${esc(u.email)}">${esc(u.full_name)}·${esc(u.city)}（待发${u.pending_count}/已达${u.delivered_count} · 礼品卡¥${u.gift_card_balance}）</option>`
          )
          .join("")
      : `<option value="">当前筛选无匹配买家</option>`;
  }

  async function loadProducts() {
    const params = new URLSearchParams();
    if (state.sessionId) params.set("session_id", state.sessionId);
    if ($("prod-q").value.trim()) params.set("q", $("prod-q").value.trim());
    if ($("prod-cat").value) params.set("category", $("prod-cat").value);
    if ($("prod-max").value) params.set("max_price", $("prod-max").value);
    params.set("use_profile", $("prod-use-profile").checked ? "true" : "false");
    params.set("limit", "16");

    const res = await api(`/api/products?${params.toString()}`);
    const catSel = $("prod-cat");
    if (catSel.options.length <= 1 && res.categories) {
      res.categories.forEach((c) => {
        const opt = document.createElement("option");
        opt.value = c;
        opt.textContent = c;
        catSel.appendChild(opt);
      });
    }
    const excluded = res.excluded_by_profile_count || 0;
    const applied = (res.applied_profile || []).length;
    const useProfileChecked = $("prod-use-profile").checked;
    const scopeLabel = $("prod-cat").value ? `品类「${$("prod-cat").value}」` : "全部品类";
    let profileHint = "";
    if (!state.sessionId && useProfileChecked) {
      profileHint = " · 未登录，暂按价格升序展示前 16 款";
    } else if (useProfileChecked && applied === 0) {
      profileHint = " · 当前买家暂无长期画像（先去“用户画像”注入或添加偏好即可看到排序变化）";
    } else if (useProfileChecked && applied > 0) {
      profileHint =
        ` · 画像已生效（应用 ${applied} 条偏好` +
        (excluded > 0 ? `，硬避雷过滤 ${excluded} 款` : "") +
        "，按画像匹配度优先排序）";
    } else {
      profileHint = " · 已关闭画像，按价格升序展示";
    }
    $("products-meta").textContent = `${scopeLabel}命中 ${res.total_matched} 款有货规格（展示前 ${Math.min(16, res.results?.length || 0)} 款）${profileHint}`;

    const list = res.results?.length ? res.results : res.fallback_candidates || [];
    $("products-list").innerHTML = list.length
      ? list
          .map((item) => {
            const opts = Object.values(item.options || {}).join(" / ");
            const prefs = (item.matched_preferences || [])
              .map((p) => `${p.polarity === "prefer" ? "✓" : "!"}${p.value}`)
              .join(" ");
            return `
              <div class="item-card">
                <div class="item-card-head">
                  <strong>${esc(item.product_name)}</strong>
                  <span class="pill pill-accent">¥${Number(item.price).toFixed(2)}</span>
                </div>
                <div>${esc(opts)}</div>
                ${prefs ? `<div class="hint-text">命中画像：${esc(prefs)}</div>` : ""}
                <div class="item-card-actions">
                  <button class="btn btn-secondary btn-sm" data-ask-item="${esc(item.product_name)} ${esc(opts)} (规格 ${esc(item.item_id)}，¥${Number(item.price).toFixed(2)})">咨询 / 下单</button>
                </div>
              </div>
            `;
          })
          .join("")
      : `<div class="empty-hint">当前条件下暂无匹配商品</div>`;

    $("products-list").querySelectorAll("[data-ask-item]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("chat-input").value = `我想买这款商品：${btn.dataset.askItem}，请帮我用默认地址准备下单。`;
        $("chat-input").focus();
      });
    });
  }

  async function loginWithEmail(email) {
    if (!email) return;
    try {
      const data = await api("/api/session/open", {
        method: "POST",
        body: JSON.stringify({ email }),
      });
      state.sessionId = data.session_id;
      state.data = data;
      $("chat-stream").innerHTML = `
        <div class="welcome-card">
          <h3>已登录：${esc(data.user.name.last_name)}${esc(data.user.name.first_name)}</h3>
          <p>现在可以直接发消息体验导购、画像推荐、两阶段确认下单或订单售后办理！</p>
        </div>
      `;
      renderAll();
      await loadProducts();
    } catch (err) {
      alert(err.message);
    }
  }

  async function sendMessage(text) {
    if (!state.sessionId || state.sending || !text.trim()) return;
    state.sending = true;
    $("btn-send").disabled = true;
    const stream = $("chat-stream");
    const placeholder = document.createElement("div");
    placeholder.className = "msg-row assistant";
    placeholder.innerHTML = `<div class="bubble typing">TTWill 正在检索与调度子 Agent…</div>`;
    const userBubble = document.createElement("div");
    userBubble.className = "msg-row user";
    userBubble.innerHTML = `<div class="bubble">${esc(text)}</div>`;
    stream.appendChild(userBubble);
    stream.appendChild(placeholder);
    stream.scrollTop = stream.scrollHeight;

    try {
      state.data = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId, message: text }),
      });
      renderAll();
      await loadProducts();
    } catch (err) {
      placeholder.innerHTML = `<div class="bubble">请求出错：${esc(err.message)}</div>`;
    } finally {
      state.sending = false;
      $("btn-send").disabled = false;
    }
  }

  // 事件绑定
  $("user-segment").addEventListener("change", loadPresetUsers);
  $("user-city").addEventListener("change", loadPresetUsers);
  $("btn-login").addEventListener("click", () => loginWithEmail($("preset-users").value));
  $("btn-manual-login").addEventListener("click", () =>
    loginWithEmail($("manual-email").value.trim())
  );

  $("btn-toggle-inspector").addEventListener("click", () => {
    const ws = $("workspace");
    ws.classList.toggle("no-inspector");
    $("btn-toggle-inspector").textContent = ws.classList.contains("no-inspector")
      ? "显示观测面板"
      : "隐藏观测面板";
  });

  $("btn-reset-demo").addEventListener("click", async () => {
    if (!confirm("确定重置演示库并清空当前对话吗？")) return;
    await api("/api/demo/reset", { method: "POST" });
    state.sessionId = null;
    state.data = null;
    await loadPresetUsers();
    renderAll();
    await loadProducts();
  });

  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      ["orders", "profile", "products"].forEach((name) => {
        $(`tab-${name}`).classList.toggle("hidden", tab.dataset.tab !== name);
      });
    });
  });

  $("btn-seed-profile").addEventListener("click", async () => {
    if (!state.sessionId) return alert("请先登录买家");
    state.data = await api(
      `/api/session/${encodeURIComponent(state.sessionId)}/profile/seed`,
      { method: "POST" }
    );
    renderAll();
    await loadProducts();
  });

  $("profile-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.sessionId) return alert("请先登录买家");
    state.data = await api(`/api/session/${encodeURIComponent(state.sessionId)}/profile`, {
      method: "POST",
      body: JSON.stringify({
        category: $("pf-cat").value.trim(),
        attribute: $("pf-attr").value.trim(),
        value: $("pf-val").value.trim(),
        polarity: $("pf-pol").value,
        source: "explicit",
        evidence: "用户通过演示台手动添加",
        scope: "long_term",
      }),
    });
    $("pf-cat").value = "";
    $("pf-attr").value = "";
    $("pf-val").value = "";
    renderAll();
    await loadProducts();
  });

  $("btn-search-prod").addEventListener("click", loadProducts);
  $("prod-cat").addEventListener("change", loadProducts);
  $("prod-use-profile").addEventListener("change", loadProducts);

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (!state.sessionId) return alert("请先在左侧登录一位买家");
      sendMessage(chip.dataset.prompt);
    });
  });

  $("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = $("chat-input").value.trim();
    if (!text) return;
    $("chat-input").value = "";
    sendMessage(text);
  });

  $("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });

  // 初始化：支持通过 ?session_id= 恢复已有演示会话
  (async () => {
    try {
      await loadPresetUsers();
      const sid = new URLSearchParams(window.location.search).get("session_id");
      if (sid) {
        state.data = await api(`/api/session/${encodeURIComponent(sid)}/state`);
        state.sessionId = sid;
        renderAll();
      }
      await loadProducts();
    } catch (err) {
      console.error(err);
    }
  })();
})();

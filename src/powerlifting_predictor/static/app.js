"use strict";

const $ = (id) => document.getElementById(id);
const LIFTS = ["squat", "bench", "deadlift"];
const PREFILLED = ["bodyweight", "equipment", "federation", "tested"];
const STATES = ["open", "made", "missed", "passed"];
const SYMBOLS = { open: "–", made: "✓", missed: "✗", passed: "pass" };
const title = (text) => text[0].toUpperCase() + text.slice(1);
const kg = (value) => String(Math.round(value * 10) / 10);

let lifter = null; // {name} from the data, {name, csv} uploaded, {isNew: true}, or null
let attemptsOf = null; // name of the lifter the attempt boxes belong to
let prefilled = false; // the meet inputs come from a lifter's last meet
let live = false;
let latest = 0; // number of the newest request; older answers are ignored

/** Show or hide a fieldset; hidden inputs are disabled, so they can't fail validation. */
function show(id, visible) {
  $(id).hidden = $(id).disabled = !visible;
}

/** Element with text content (never HTML: names come from files and the data). */
function el(tag, text = "", props = {}) {
  return Object.assign(document.createElement(tag), { textContent: text }, props);
}

async function api(path, body) {
  const options = body && {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (response.ok) return data;
  throw new Error(data.detail || "The server could not answer.");
}

// --- lifter ---------------------------------------------------------------------------------

function choose(next, info) {
  lifter = next;
  latest++; // an answer for the previous lifter must not appear any more
  $("choose").hidden = lifter !== null;
  $("chosen").hidden = lifter === null;
  show("new-fields", Boolean(lifter?.isNew));
  if (lifter && (lifter.isNew || lifter.name !== attemptsOf)) {
    clearAttempts();
    attemptsOf = lifter.name;
  }
  if (lifter?.isNew && prefilled) {
    for (const key of PREFILLED) $(key).value = "";
    prefilled = false;
  }
  $("matches").replaceChildren();
  if (lifter?.isNew) $("chosen-text").textContent = "New lifter, no past meets.";
  if (info) {
    const meets = `${info.meets} meet${info.meets === 1 ? "" : "s"}`;
    $("chosen-text").textContent = `${info.name}: ${meets}, last ${info.date} (${kg(info.total)} kg).`;
    for (const key of PREFILLED) $(key).value = info[key];
    prefilled = true;
  }
  update();
}

/** Search lifters while typing in `input`; `pick` gets the chosen one. */
function lifterSearch(input, list, error, pick) {
  let timer;
  const search = async () => {
    const query = input.value.trim();
    if (query.length < 3) return list.replaceChildren();
    try {
      const found = await api(`api/lifters?q=${encodeURIComponent(query)}`);
      if (query !== input.value.trim() || input.parentElement.hidden) return;
      const items = found.map((info) => {
        const button = el("button", info.name, { type: "button" });
        button.append(el("small", `${info.meets} meets, last ${info.date}, ${info.federation}, ${kg(info.total)} kg at ${kg(info.bodyweight)} kg`));
        button.addEventListener("click", () => pick(info));
        const item = el("li");
        item.append(button);
        return item;
      });
      list.replaceChildren(...(items.length ? items : [el("li", "No lifter found.", { className: "hint" })]));
    } catch (problem) {
      error.textContent = problem.message;
    }
  };
  input.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(search, 200);
  });
}
lifterSearch($("search"), $("matches"), $("error"), (info) => choose({ name: info.name }, info));

$("csv").addEventListener("change", async () => {
  const file = $("csv").files[0];
  $("csv").value = ""; // the same file can be chosen again
  if (!file) return;
  const request = ++latest;
  try {
    const csv = await file.text();
    const info = await api("api/csv", { csv });
    if (request === latest) choose({ name: info.name, csv }, info);
  } catch (error) {
    $("error").textContent = error.message;
  }
});
$("new").addEventListener("click", () => choose({ isNew: true }));
$("change").addEventListener("click", () => {
  choose(null);
  $("search").focus();
});

// --- attempts -------------------------------------------------------------------------------

let tapTimer;
const boxes = {}; // lift -> three {input, button}
for (const lift of LIFTS) {
  $("grid").append(el("span", title(lift)));
  boxes[lift] = [1, 2, 3].map((number) => {
    const name = `${title(lift)} attempt ${number}`;
    const input = el("input", "", { type: "number", min: 20, max: 600, step: "any", inputMode: "decimal", placeholder: "kg" });
    const button = el("button", SYMBOLS.open, { type: "button" });
    input.setAttribute("aria-label", `${name}, weight in kg`);
    const setState = (state) => {
      button.dataset.state = state;
      button.textContent = SYMBOLS[state];
      button.setAttribute("aria-label", `${name}: ${state === "open" ? "not lifted yet" : state}`);
    };
    setState("open");
    button.addEventListener("click", () => {
      let next = STATES[(STATES.indexOf(button.dataset.state) + 1) % STATES.length];
      if (!input.value && next !== "open") next = "passed"; // no weight: can only be skipped
      setState(next);
      clearTimeout(tapTimer); // one request after tapping through the states
      tapTimer = setTimeout(update, 250);
    });
    const cell = el("div");
    cell.append(input, button);
    $("grid").append(cell);
    return { input, button, setState };
  });
}

function clearAttempts() {
  for (const { input, setState } of Object.values(boxes).flat()) {
    input.value = "";
    setState("open");
  }
}

/** Attempts done, lifts ended early and the declared next weight, from the boxes. */
function readAttempts() {
  const result = { attempts: {}, passed: [], next_weight: null };
  let current = true; // still looking for the lift in progress
  for (const lift of LIFTS) {
    const done = [];
    let ended = false; // reached an attempt that is open or passed
    for (const { input, button } of boxes[lift]) {
      const state = button.dataset.state;
      const weight = input.valueAsNumber;
      if (state === "made" || state === "missed") {
        if (ended) throw new Error(`${title(lift)}: fill in the attempts in order.`);
        if (!(weight > 0)) throw new Error(`${title(lift)}: an attempt has no weight.`);
        done.push(state === "made" ? weight : -weight);
      } else if (!ended) {
        ended = true;
        if (state === "passed") {
          result.passed.push(lift);
        } else if (current) {
          current = false;
          if (weight > 0) result.next_weight = weight;
        }
      }
    }
    if (done.length) result.attempts[lift] = done;
  }
  return result;
}

// --- prediction -----------------------------------------------------------------------------

function table(head, rows, className = "") {
  const result = el("table", "", { className });
  const header = el("tr");
  header.append(...head.map((text) => el("th", text, { scope: "col" })));
  result.append(header, ...rows);
  return result;
}

function cells(values, className = "") {
  const row = el("tr", "", { className });
  row.append(...values.map((value) => el("td", value)));
  return row;
}

function showRun(run) {
  const rows = run.rows.map(({ lift, status, centre, ranges }) => {
    const name = title(lift);
    if (status === "bombed") return cells([name, lift === "total" ? "none" : "bombed", "", "", ""], lift);
    const shown = status === "done"
      ? ["done", "", ""]
      : ranges.map(([low, high]) => `${Math.round(low)}–${Math.round(high)}`);
    return cells([name, kg(centre), ...shown], lift);
  });
  return [...(run.title ? [el("h3", run.title)] : []), table(["kg", "Expected", "50% range", "80% range", "95% range"], rows, "lifts")];
}

function showAttempt(next) {
  if (!next) return [el("h2", "Next attempt"), el("p", "All three lifts are done.")];
  const rows = next.chances.map(({ weight, chance }) =>
    cells([`${kg(weight)} kg${weight === next.declared ? " (declared)" : ""}`, `${Math.round(chance * 100)}%`],
      weight === next.declared ? "declared" : ""));
  return [
    el("h2", `Next attempt: ${next.lift} ${next.attempt}`),
    el("p", `${kg(next.weight)} kg`, { className: "weight" }),
    el("p", `Most likely weight; 80% range ${kg(next.range[0])}–${kg(next.range[1])} kg.`, { className: "hint" }),
    table(["Weight", "Chance to make it"], rows),
    ...(next.warning ? [el("p", next.warning, { className: "hint" })] : []),
  ];
}

async function update() {
  const request = ++latest;
  const all = Object.values(boxes).flat();
  $("lights").hidden = !(live && all.every(({ button }) => button.dataset.state === "made")); // 9/9
  $("error").textContent = "";
  if (!lifter) {
    $("output").replaceChildren(el("p", "Choose a lifter to see the prediction.", { className: "hint" }));
    return;
  }
  if (!$("form").reportValidity()) {
    $("output").replaceChildren(); // the old answer doesn't belong to these inputs
    return;
  }
  try {
    const answer = await api("api/predict", {
      ...(lifter.isNew
        ? { sex: $("sex").value, age: $("age").value || null }
        : lifter.csv ? { csv: lifter.csv } : { name: lifter.name }),
      date: $("date").value || null,
      bodyweight: $("bodyweight").value || null,
      equipment: $("equipment").value || null,
      tested: $("tested").value || null,
      federation: $("federation").value.trim() || null,
      live,
      ...(live ? readAttempts() : {}),
    });
    if (request !== latest) return;
    $("output").replaceChildren(
      ...(live ? showAttempt(answer.next_attempt) : []),
      el("h2", "Prediction"),
      ...answer.runs.flatMap(showRun),
    );
  } catch (error) {
    if (request !== latest) return;
    $("output").replaceChildren();
    $("error").textContent = error.message;
  }
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  update();
});
$("form").addEventListener("change", (event) => {
  if (lifter && !["search", "csv"].includes(event.target.id)) update();
});

// --- create meet ----------------------------------------------------------------------------

const SETTINGS = ["date", "equipment", "tested", "federation"];
const SEXES = { F: "Women", M: "Men" };
const answers = new Map(); // request as text -> promise of the prediction
let classes = null; // sex -> class names, from the server
let entries = []; // {name, sex, weight_class, isNew}
let latestRanking = 0;

function saveMeet() {
  const settings = Object.fromEntries(SETTINGS.map((key) => [key, $(`create-${key}`).value]));
  try {
    localStorage.setItem("meet", JSON.stringify({ settings, entries }));
  } catch { /* storage is blocked or full: the meet lasts until the page is closed */ }
}

function loadMeet() {
  try {
    const saved = JSON.parse(localStorage.getItem("meet"));
    if (!saved) return;
    entries = saved.entries.filter((entry) => classes[entry.sex]?.includes(entry.weight_class));
    for (const key of SETTINGS) {
      if (saved.settings[key]) $(`create-${key}`).value = saved.settings[key];
    }
  } catch { /* unreadable: start with an empty meet */ }
}

function addEntry(entry) {
  $("create-error").textContent = "";
  if (entries.some(({ name, isNew }) => name === entry.name && isNew === entry.isNew)) {
    $("create-error").textContent = `${entry.name} is already in the meet.`;
    return false;
  }
  entries.unshift(entry); // newest on top: the list scrolls
  showEntries();
  rank();
  return true;
}

function showEntries() {
  $("entries-section").hidden = !entries.length;
  $("entries-title").textContent = `Lifters (${entries.length})`;
  $("entries").replaceChildren(...entries.map((entry) => {
    const select = el("select");
    select.append(...classes[entry.sex].map((value) => el("option", `${value} kg`, { value })));
    select.value = entry.weight_class;
    select.setAttribute("aria-label", `Weight class of ${entry.name}`);
    select.addEventListener("change", () => {
      entry.weight_class = select.value;
    }); // the form's change event then updates the ranking
    const remove = el("button", "Remove", { type: "button", className: "link" });
    remove.setAttribute("aria-label", `Remove ${entry.name}`);
    remove.addEventListener("click", () => {
      entries = entries.filter((other) => other !== entry);
      showEntries();
      rank();
    });
    const item = el("li");
    item.append(el("span", entry.name), select, remove);
    return item;
  }));
}

/** The prediction of one lifter; asked only once for the same inputs. */
function predictEntry(body) {
  const key = JSON.stringify(body);
  if (!answers.has(key)) {
    const answer = api("api/entry", body);
    answers.set(key, answer);
    answer.catch(() => answers.delete(key)); // ask again next time
  }
  return answers.get(key);
}

function rankingTable(ranked, head, values) {
  const rows = ranked.map((lifter, index) => {
    const row = cells([index + 1, lifter.name, ...values(lifter)]);
    if (!lifter.meets) row.children[1].append(el("small", "no past meets"));
    row.children[2].className = "main";
    return row;
  });
  return table(["", "Lifter", ...head], rows, "ranking");
}

async function rank() {
  const request = ++latestRanking;
  saveMeet();
  if (!entries.length) {
    $("ranking").replaceChildren(el("p", "Add lifters to see the ranking.", { className: "hint" }));
    return;
  }
  if (!$("create-form").reportValidity()) return $("ranking").replaceChildren();
  const settings = {
    date: $("create-date").value,
    equipment: $("create-equipment").value,
    tested: $("create-tested").value,
    federation: $("create-federation").value.trim() || null,
  };
  const problems = new Set();
  const status = el("p", "", { className: "hint" });
  let done = 0;
  const waiting = setTimeout(() => request === latestRanking && $("ranking").replaceChildren(status), 400);
  const lifters = await Promise.all(entries.map(async ({ name, sex, weight_class, isNew }) => {
    try {
      const answer = await predictEntry({ name: isNew ? null : name, sex, weight_class, ...settings });
      return { name, sex, weight_class, ...answer };
    } catch (error) {
      problems.add(error.message);
      return null;
    } finally {
      status.textContent = `Predicting: ${++done} of ${entries.length} lifters`;
    }
  }));
  clearTimeout(waiting);
  if (request !== latestRanking) return;
  $("create-error").textContent = [...problems].join(" ");
  const ranked = lifters.filter(Boolean);
  const label = ({ sex, weight_class }) => `${SEXES[sex]} ${weight_class} kg`;
  const points = ({ dots }) => (dots === null ? "–" : dots.toFixed(1));
  const perClass = Object.keys(SEXES).flatMap((sex) => classes[sex].flatMap((name) => {
    const group = ranked.filter((lifter) => lifter.sex === sex && lifter.weight_class === name);
    if (!group.length) return [];
    group.sort((a, b) => b.total - a.total);
    return [
      el("h2", label(group[0])),
      rankingTable(group, ["Total (kg)", "80% range", "Dots"], (lifter) =>
        [lifter.total.toFixed(1), lifter.range.map(Math.round).join("–"), points(lifter)]),
    ];
  }));
  const byDots = ranked.filter(({ dots }) => dots !== null).sort((a, b) => b.dots - a.dots);
  $("ranking").replaceChildren(
    ...perClass,
    ...(byDots.length ? [
      el("h2", "All classes by Dots"),
      rankingTable(byDots, ["Dots", "Total (kg)", "Class"], (lifter) => [points(lifter), lifter.total.toFixed(1), label(lifter)]),
    ] : []),
  );
}

lifterSearch($("entry-search"), $("entry-matches"), $("create-error"), ({ name, sex, weight_class }) => {
  addEntry({ name, sex, weight_class, isNew: false });
  $("entry-search").value = "";
  $("entry-matches").replaceChildren();
  $("entry-search").focus();
});
$("entry-new").addEventListener("click", () => {
  show("entry-fields", $("entry-fields").hidden);
  if (!$("entry-fields").hidden) $("entry-name").focus();
});
function showNewClasses() {
  $("entry-class").replaceChildren(...classes[$("entry-sex").value].map((value) => el("option", `${value} kg`, { value })));
}
$("entry-sex").addEventListener("change", showNewClasses);
function addNew() {
  const name = $("entry-name").value.trim();
  if (!name) return $("entry-name").focus();
  if (addEntry({ name, sex: $("entry-sex").value, weight_class: $("entry-class").value, isNew: true })) $("entry-name").value = "";
}
$("entry-add").addEventListener("click", addNew);
$("entries-clear").addEventListener("click", () => {
  if (!confirm("Remove all lifters from this meet?")) return;
  entries = [];
  showEntries();
  rank();
});
$("create-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (document.activeElement === $("entry-name")) addNew();
});
$("create-form").addEventListener("change", (event) => {
  if (classes && !event.target.id.startsWith("entry-")) rank();
});

// --- pages ----------------------------------------------------------------------------------

function showPage() {
  const page = ["#live", "#create", "#about"].includes(location.hash) ? location.hash : "#predict";
  live = page === "#live";
  $("tool").hidden = !["#predict", "#live"].includes(page);
  $("create").hidden = page !== "#create";
  $("about").hidden = page !== "#about";
  show("attempts", live);
  $("tool").classList.toggle("live", live);
  for (const link of document.querySelectorAll("nav a")) {
    if (link.getAttribute("href") === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("output").replaceChildren();
  if (!$("tool").hidden) update();
  if (!$("create").hidden && classes) rank();
}

const now = new Date();
$("date").value = $("create-date").value = new Date(now - now.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
addEventListener("hashchange", () => {
  showPage();
  scrollTo(0, 0);
});
showPage();
api("api/info").then((info) => {
  $("data-until").textContent = info.data_until;
  $("federations").replaceChildren(...info.federations.map((value) => el("option", "", { value })));
  classes = info.classes;
  loadMeet();
  showNewClasses();
  showEntries();
  if (!$("create").hidden) rank();
}, (error) => { $("error").textContent = $("create-error").textContent = error.message; });

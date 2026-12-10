/* Octagon IQ: how many bouts on the card are still to be fought.

   Reads the event's Wikipedia page (the same page the card comes from), where volunteers fill in each
   result within minutes of the fight. A bout counts as done once it has a winner ("def.") or a method:
   a draw or a no contest keeps "vs." but gets a method such as "Draw (majority)". Bouts whose opponent
   is not announced are left out, as in src/upcoming.py. Tested in tests/test_card_progress.py. */
"use strict";

const UNANNOUNCED = ["", "TBA", "TBD", "TBC", "OPPONENT TBA", "OPPONENT TBD"];

// Split a template's fields on "|", but not inside [[links]] or {{templates}} (as src/backfill.py _fields).
function templateFields(inner) {
  const out = []; let cur = "", depth = 0;
  for (let i = 0; i < inner.length; i++) {
    const two = inner.slice(i, i + 2);
    if (two === "[[" || two === "{{") { depth++; cur += two; i++; continue; }
    if (two === "]]" || two === "}}") { depth = Math.max(0, depth - 1); cur += two; i++; continue; }
    if (inner[i] === "|" && depth === 0) { out.push(cur.trim()); cur = ""; continue; }
    cur += inner[i];
  }
  out.push(cur.trim());
  return out;
}

// '[[Diego Lopes (fighter)|Diego Lopes]]' -> 'Diego Lopes'; '{{nowrap|KO (punch)}}' -> 'KO (punch)'.
function plainText(s) {
  return String(s)
    .replace(/\{\{\s*(?:nowrap|nobr|small)\s*\|([^{}]*)\}\}/gi, "$1")
    .replace(/\[\[(?:[^\]|]*\|)?([^\]]*)\]\]/g, "$1")
    .replace(/\{\{[^{}]*\}\}/g, "")
    .replace(/'{2,}/g, "")
    .replace(/\s+/g, " ").trim();
}

// {total, done, left} for the page's "Fight card" (or, once renamed, "Results") section; null if there is none.
function cardProgress(wikitext) {
  const t = String(wikitext || "")
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<ref[^>]*\/>|<ref[\s\S]*?<\/ref>/g, "");
  const head = /^==\s*(?:Fight card|Results)\s*==[ \t]*$/m.exec(t);
  if (!head) return null;
  let seg = t.slice(head.index + head[0].length);
  const end = seg.search(/\n==[^=]/);
  if (end >= 0) seg = seg.slice(0, end);

  let total = 0, done = 0, i = 0;
  while ((i = seg.indexOf("{{MMAevent bout", i)) >= 0) {
    let depth = 0, j = i;                                  // find the template's own closing }}
    for (; j < seg.length; j++) {
      if (seg.startsWith("{{", j)) { depth++; j++; }
      else if (seg.startsWith("}}", j)) { depth--; j++; if (depth === 0) break; }
    }
    if (depth !== 0) break;                                // cut off mid-edit: stop here
    const inner = seg.slice(i + 2, j - 1);
    const bar = inner.indexOf("|");
    const f = bar < 0 ? [] : templateFields(inner.slice(bar + 1));
    while (f.length < 8) f.push("");
    const [, red, rel, blue, method] = f;
    i = j + 1;
    if ([red, blue].some(x => UNANNOUNCED.includes(plainText(x).toUpperCase().replace(/\.$/, "")))) continue;
    total++;
    if (/^def/i.test(plainText(rel)) || plainText(method) !== "") done++;
  }
  return total ? { total, done, left: total - done } : null;
}

if (typeof module !== "undefined" && module.exports) module.exports = { cardProgress };

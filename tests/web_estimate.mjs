// Runs the static page's own getEstimate() in Node for the cars given on stdin (JSON lines).
import { readFileSync } from "node:fs";
const html = readFileSync(new URL("../web/index.html", import.meta.url), "utf8");
const lines = html.split("\n");
const pick = (prefix) => lines.find((l) => l.startsWith(prefix));
const start = html.indexOf("let DATA = null;"), end = html.indexOf("let timer, seq");
const data = JSON.parse(readFileSync(new URL("../web/data.json", import.meta.url), "utf8"));
const src = [pick("const CATALOGUE ="), pick("const MAKES ="), html.slice(start, end),
             "return getEstimate;"].join("\n");
const getEstimate = new Function("fetch", src)(async () => ({ json: async () => data }));
const cars = JSON.parse(readFileSync(0, "utf8"));
const out = [];
for (const c of cars) {
  const r = await getEstimate(c);
  out.push({ price: r.price, low: r.low, high: r.high, reliability: r.reliability });
}
console.log(JSON.stringify(out));

// Check that web/tiny_engine.js answers exactly like the 8-bit Python model on stored test prompts.
//   node scripts/checks/check_tiny_engine.js            (needs web/bundles/tiny_agent.json with "export" and "engine_check")
const fs = require("fs"), path = require("path");
global.window = {}; global.atob = s => Buffer.from(s, "base64").toString("binary");
eval(fs.readFileSync(path.join(__dirname, "../../web/tiny_engine.js"), "utf8"));
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "../../web/bundles/tiny_agent.json"), "utf8"));
let same = 0, n = 0;
for (const [name, rows] of Object.entries(D.engine_check)) {
  const net = window.TinyEngine.load(D.export, name);
  for (const r of rows) {
    const got = window.TinyEngine.answer(net, r.prompt).text;
    n++; if (got === r.answer.replace(/\n$/, "")) same++; else console.log("DIFF", name, JSON.stringify(r.prompt.slice(-40)), JSON.stringify(got), JSON.stringify(r.answer));
  }
}
console.log(`same ${same}/${n}`);
process.exit(same === n ? 0 : 1);

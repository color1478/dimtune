/* Cross-language check: DimTuneViz.reward must agree with
 * dimtune.metrics.weighted_reward. The studio re-scores every candidate in the
 * browser when a weight slider moves, so a drift here would silently show the
 * user a different ranking than the server would have produced.
 *
 * Driven by tests/test_viz.py::test_reward_parity_with_javascript — reads
 * cases from stdin as JSON, writes the JS rewards to stdout.
 */
const fs = require("fs");
const path = require("path");

global.window = {};
const src = fs.readFileSync(
  path.join(__dirname, "..", "src", "dimtune", "viz", "assets", "viz.js"), "utf8");
new Function(src).call(global);   // populates window.DimTuneViz

const cases = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(
  cases.map((c) => global.window.DimTuneViz.reward(c.metrics, c.weights))));

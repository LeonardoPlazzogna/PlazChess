// The games of LR1's ladder against Stockfish (the conductor's ladder_c<N>
// folder, here cycle 1000), as UCI moves: the material of
// uci/tests/same_move_networks.py and uci/tests/endgames.mjs. The moves are
// read with the site's chess rules ($PLAZ_CHESS_RULES: the Plaz site's
// public/engines/chess/engine/rules.js, checked with perft), each SAN matched
// against the legal moves of the position.
//   node uci/tests/ladder_games.mjs <ladder_c1000 folder> <out.json>
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const RULES = process.env.PLAZ_CHESS_RULES;
if (!RULES) throw new Error("set PLAZ_CHESS_RULES to the Plaz site's public/engines/chess/engine/rules.js");
const R = await import(pathToFileURL(RULES).href);

const [dir, out] = process.argv.slice(2);
const clean = (s) => s.replace(/[+#!?]/g, "");
const games = [];
for (const levelDir of readdirSync(dir).filter((d) => d.startsWith("pgn_"))) {
  const level = Number(levelDir.slice(4));
  for (const file of readdirSync(path.join(dir, levelDir))) {
    const text = readFileSync(path.join(dir, levelDir, file), "utf8");
    for (const chunk of text.split(/\n(?=\[Event )/)) {
      const tag = (name) => (chunk.match(new RegExp(`\\[${name} "([^"]*)"\\]`)) ?? [])[1];
      const event = tag("Event");
      if (!event) continue;
      const body = chunk.split(/\n\n/).slice(1).join(" ");
      const tokens = body.replace(/\{[^}]*\}/g, " ").split(/\s+/)
        .filter((t) => t && !/^\d+\.+$/.test(t) && !/^(1-0|0-1|1\/2-1\/2|\*)$/.test(t))
        .map((t) => t.replace(/^\d+\.+/, ""));
      let pos = R.fromFen(R.START_FEN);
      const moves = [];
      for (const t of tokens) {
        const legal = R.legalMoves(pos);
        const m = legal.find((x) => clean(R.san(pos, x, legal)) === clean(t));
        if (!m) throw new Error(`${file}: no legal move ${t} after ${moves.join(" ")}`);
        moves.push(R.uci(m));
        pos = R.play(pos, m);
      }
      games.push({
        level, file, round: Number(tag("Round")),
        network: event.includes("network White") ? "white" : "black",
        result: tag("Result"), termination: tag("Termination"),
        moves, fen: R.toFen(pos),
      });
    }
  }
}
writeFileSync(out, JSON.stringify(games));
const count = (f) => games.filter(f).length;
console.log(`${games.length} games, ${games.reduce((s, g) => s + g.moves.length, 0)} plies`);
for (const level of [...new Set(games.map((g) => g.level))].sort()) {
  const tb = games.filter((g) => g.level === level && g.termination === "tablebase");
  const netScore = (g) => (g.result === "1/2-1/2" ? "draw" : (g.result === "1-0") === (g.network === "white") ? "win" : "loss");
  const by = (k) => tb.filter((g) => netScore(g) === k).length;
  console.log(`level ${level}: ${count((g) => g.level === level)} games; tablebase: ${tb.length} (network ${by("win")} won, ${by("draw")} drawn, ${by("loss")} lost)`);
}

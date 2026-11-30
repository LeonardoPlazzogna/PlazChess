// The ladder ended a game when the tablebases (the
// solved endgames of few pieces) knew its result. The engine people download
// has none: does it reach that result on the board? Every game the
// tablebases gave the network as won, replayed `runs` times (default 2) from
// the position of the adjudication, with all the moves before it: PlazChess
// (the package's engine and network, "go nodes 600") against Stockfish with
// the ladder's settings (1 thread, 16 MB hash, UCI_LimitStrength, the game's
// UCI_Elo, "go nodes 150000"; stockfish_ladder.py). The game ends by the rules
// (the Plaz site's public/engines/chess/engine/rules.js, whose path goes in
// $PLAZ_CHESS_RULES) or as a draw at ply 300, the ladder's limit. The moves
// played on the board are saved with each result. NOT repeatable: Stockfish
// with UCI_LimitStrength chooses partly at random.
//   node uci/tests/endgames.mjs <ladder_games.json> <plazchess> <stockfish> <out.json> [set] [runs]
// set "wins" (default): every level of the games; "wins2600": one level only.
// PLAZ_OPTIONS (environment), e.g. "MateSolver=false;MovesLeft=false": UCI
// options for PlazChess (MateSolver and MovesLeft, the two ways to finish won
// endgames, are on by default).
import { spawn } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

if (!process.env.PLAZ_CHESS_RULES) throw new Error("set PLAZ_CHESS_RULES to the Plaz site's public/engines/chess/engine/rules.js");
const R = await import(pathToFileURL(process.env.PLAZ_CHESS_RULES).href);
const [gamesFile, plazExe, sfExe, out, set = "wins", runsArg = "2"] = process.argv.slice(2);
const runs = Number(runsArg);
const games = JSON.parse(readFileSync(gamesFile, "utf8"));

const score = (g) => (g.result === "1/2-1/2" ? "draw" : (g.result === "1-0") === (g.network === "white") ? "win" : "loss");
const tb = games.filter((g) => g.termination === "tablebase").sort((x, y) => x.level - y.level || x.file.localeCompare(y.file) || x.round - y.round);
const won = tb.filter((g) => score(g) === "win");
const winsLevels = set === "wins" ? [...new Set(won.map((g) => g.level))]
  : /^wins\d+$/.test(set) ? [Number(set.slice(4))]
  : (() => { throw new Error(`unknown set ${set}: "wins" or "wins<level>"`); })();
const chosen = won.filter((g) => winsLevels.includes(g.level))
  .flatMap((g) => Array.from({ length: runs }, (_, run) => ({ ...g, run: run + 1 })));

function engine(exe) {
  const p = spawn(exe, [], { stdio: ["pipe", "pipe", "ignore"] });
  let buf = "";
  const waiters = [];
  p.stdout.on("data", (d) => {
    buf += d.toString();
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i).replace(/\r$/, "");
      buf = buf.slice(i + 1);
      const w = waiters[0];
      if (w && line.startsWith(w.prefix)) { waiters.shift(); w.resolve(line); }
    }
  });
  return {
    send: (s) => p.stdin.write(s + "\n"),
    until: (prefix) => new Promise((resolve) => waiters.push({ prefix, resolve })),
    quit: () => { p.stdin.write("quit\n"); },
  };
}

const results = [];
for (const [i, g] of chosen.entries()) {
  const plaz = engine(plazExe), sf = engine(sfExe);
  plaz.send("uci"); await plaz.until("uciok");
  for (const o of (process.env.PLAZ_OPTIONS ?? "").split(";").filter(Boolean)) {
    const [name, value] = o.split("=");
    plaz.send(`setoption name ${name} value ${value}`);
  }
  sf.send("uci"); await sf.until("uciok");
  for (const o of ["Threads value 1", "Hash value 16", "UCI_LimitStrength value true", `UCI_Elo value ${g.level}`])
    sf.send(`setoption name ${o}`);
  for (const e of [plaz, sf]) { e.send("ucinewgame"); e.send("isready"); await e.until("readyok"); }

  const moves = g.moves.slice();
  let pos = R.fromFen(R.START_FEN);
  const history = [pos];
  for (const m of moves) { pos = R.play(pos, R.moveFromUci(pos, m)); history.push(pos); }
  const start = moves.length;
  let end = R.outcome(history);
  while (!end && moves.length < 300) {
    const networkToMove = (pos.turn === R.WHITE) === (g.network === "white");
    const e = networkToMove ? plaz : sf;
    e.send("position startpos moves " + moves.join(" "));
    e.send(networkToMove ? "go nodes 600" : "go nodes 150000");
    const best = (await e.until("bestmove")).split(" ")[1];
    const m = R.moveFromUci(pos, best);
    if (!m) throw new Error(`illegal ${best} in game ${g.file} ${g.round}`);
    moves.push(best);
    pos = R.play(pos, m);
    history.push(pos);
    end = R.outcome(history);
  }
  if (!end) end = { result: "1/2-1/2", reason: "ply-limit" };
  plaz.quit(); sf.quit();
  const r = { level: g.level, file: g.file, round: g.round, run: g.run ?? 1, network: g.network, tablebase: g.result,
              expected: score(g), board: end.result, reason: end.reason, from_ply: start, plies: moves.length - start,
              fen: g.fen, agrees: end.result === g.result, played: moves.slice(start) };
  results.push(r);
  writeFileSync(out, JSON.stringify(results, null, 1));
  console.log(`${i + 1}/${chosen.length} level ${g.level}, run ${r.run}, network ${g.network}, tablebase ${g.result} (${r.expected}): ` +
              `on the board ${end.result} by ${end.reason} after ${r.plies} more plies${r.agrees ? "" : "  DIFFERENT"}  [${g.fen}]`);
}
console.log(`tablebase wins for the network: ${results.filter((r) => r.agrees).length} of ${results.length} reached on the board`);
for (const level of winsLevels) {
  const k = results.filter((r) => r.level === level);
  const games = new Set(k.map((r) => `${r.file}#${r.round}`));
  const both = [...games].filter((id) => k.filter((r) => `${r.file}#${r.round}` === id).every((r) => r.agrees)).length;
  console.log(`level ${level}: won on the board in ${k.filter((r) => r.agrees).length} of ${k.length} games played; ` +
              `${both} of ${games.size} positions won in every run`);
}

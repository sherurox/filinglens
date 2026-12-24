// Puts the walkthrough video into public/video/ (git-ignored) before a build (FL-M10 T14), so that the
// site serves it itself: a browser may refuse to play a file from a GitHub release in a page, because
// releases are sent as downloads. The file is taken from the release once and checked by its hash.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

const URL_ = "https://github.com/sherurox/filinglens/releases/download/walkthrough-video/filinglens-walkthrough.mp4";
const SHA256 = "fa087d36897e4f960979990049c3b1b3e1eeda35653acd9669ae4bd01176989f";
const file = new URL("../public/video/filinglens-walkthrough.mp4", import.meta.url).pathname;
const hash = (bytes) => createHash("sha256").update(bytes).digest("hex");

if (existsSync(file) && hash(readFileSync(file)) === SHA256) {
  console.log("video: already here");
} else {
  let bytes;
  for (let attempt = 1; !bytes; attempt += 1) {
    try {
      const answer = await fetch(URL_);
      if (!answer.ok) throw new Error(`HTTP ${answer.status}`);
      bytes = Buffer.from(await answer.arrayBuffer());
    } catch (error) {
      if (attempt === 3) throw new Error(`video: ${URL_}: ${error.message}`);
      await new Promise((done) => setTimeout(done, 5000 * attempt));
    }
  }
  if (hash(bytes) !== SHA256) throw new Error("video: the file in the release is not the one this site expects");
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, bytes);
  console.log(`video: ${bytes.length.toLocaleString("en")} bytes`);
}

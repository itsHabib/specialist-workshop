// Headless WebKit against the local synthetic teaching interface.
const { webkit } = require("playwright");
const assert = require("node:assert/strict"),
  fs = require("node:fs"),
  { join } = require("node:path");
const base = process.argv[2],
  dir = process.argv[3];
if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(base)) throw Error("Only local tests");
(async () => {
  const browser = await webkit.launch({ headless: true });
  try {
    for (const w of [390, 1440, 320]) {
      const p = await browser.newPage({
        viewport: { width: w, height: w === 1440 ? 900 : 844 },
        hasTouch: true,
        isMobile: w < 600,
      });
      p.setDefaultTimeout(5100);
      let capture = false,
        warning = 0,
        expected = false;
      const errs = [],
        posts = [];
      p.on("pageerror", (e) => errs.push(e.message));
      p.on("console", (m) => {
        if (m.type() === "error") {
          if (capture && m.text().includes("Refused to apply a stylesheet"))
            warning++;
          else if (!expected) errs.push(m.text().slice(0, 130));
        }
      });
      await p.route("**/*", (r) => {
        const req = r.request();
        if (!req.url().startsWith(base + "/")) {
          errs.push("external request");
          return r.abort();
        }
        if (req.method() === "POST")
          posts.push([req.url(), req.postDataJSON()]);
        return r.continue();
      });
      const action = async (id) => {
        const node = p.locator("#" + id);
        if (w < 600) await node.tap();
        else {
          await node.focus();
          await p.keyboard.press("Enter");
        }
      };
      const grab = async (label) => {
        const widths = await p.evaluate(() => [
          innerWidth,
          document.documentElement.scrollWidth,
        ]);
        assert.deepEqual(widths, [w, w], label);
        if (dir) {
          capture = true;
          await p.screenshot({
            path: join(dir, label + w + ".png"),
            fullPage: true,
          });
          capture = false;
        }
      };
      await p.goto(base + "/teach");
      assert.equal(posts.length, 0);
      await grab("start");
      await action("train");
      await p.waitForSelector("#answer:visible");
      const result = async () => await p.innerText("#verdict");
      assert.match(await result(), /15 of 24.*22/);
      assert.match(await p.innerText("#why"), /identical up or down/);
      assert.equal(await p.locator("#plot button").count(), 24);
      assert.equal(await p.locator("#fix").isDisabled(), true);
      assert.equal(posts.length, 1);
      assert.match(await p.innerText("#decisionResult"), /identical.*tied/);
      await action("expensiveBelow");
      assert.match(
        await p.innerText("#decisionResult"),
        /26 calls.*82.*4 extra/,
      );
      await action("expensiveAbove");
      assert.match(
        await p.innerText("#decisionResult"),
        /32 calls.*70.*26 points/,
      );
      assert.match(await p.innerText("#decisionRule"), /75%/);
      assert.equal(posts.length, 1);
      await grab("train");
      await p.locator("#between summary").click();
      assert.equal(await p.innerText("#cutLabel"), "75%");
      await action("findLoss");
      assert.match(await p.innerText("#cutLabel"), /65.49%/);
      assert.match(await p.innerText("#cutOutcome"), /cost 2.05 extra/);
      assert.match(await p.innerText("#cutCount"), /10 fixed .* 31 broken/);
      assert.ok((await p.getAttribute("#hurtArea", "d")).length > 16);
      await p.locator("#cutSlider").focus();
      await p.keyboard.press("Home");
      assert.match(await p.innerText("#cutCount"), /26 fixed .* 82 broken/);
      await p.keyboard.press("ArrowRight");
      assert.equal(await p.innerText("#cutLabel"), "25.1%");
      await action("findLoss");
      assert.equal(posts.length, 1);
      assert.equal(
        await p.evaluate(() => document.documentElement.scrollWidth),
        w,
      );
      if (dir) {
        capture = true;
        try {
          await p
            .locator("#between")
            .screenshot({ path: join(dir, "cut" + w + ".png") });
        } finally {
          capture = false;
        }
      }
      const fingerprint = await p.textContent("#hash"),
        sample = await p.textContent("#index"),
        actual = await p.innerText("#truth"),
        s = await p.innerText("#first");
      await action("reversed");
      assert.equal(await p.textContent("#cutLabel"), "50%");
      await action("findLoss");
      assert.match(await p.innerText("#cutCount"), /5 fixed .* 16 broken/);
      await p.locator("#between summary").click();
      assert.equal(await p.getAttribute("#equalCost", "aria-pressed"), "true");
      assert.equal(await p.textContent("#index"), sample);
      assert.equal(await p.textContent("#hash"), fingerprint);
      assert.equal(await p.innerText("#truth"), actual);
      assert.notEqual(await p.innerText("#first"), s);
      assert.match(await result(), /24 of 24.*0 against/);
      await p.selectOption("#against", "rotated");
      assert.match(await p.innerText("#groupsBrief"), /won 0/);
      await p.locator("#plot button").last().click();
      await action("see");
      assert.match(await p.innerText("#index"), /Group 24 · Dot 1 /);
      await action("prev");
      assert.match(await p.innerText("#index"), /Group 23 · Dot 16/);
      assert.equal(posts.length, 1);
      await grab("reverse");
      await p.locator("#proof summary").click();
      const taking = p.waitForEvent("download");
      await action("save");
      const dl = await taking;
      const evidence = JSON.parse(fs.readFileSync(await dl.path(), "utf8"));
      assert.equal(fingerprint, "Fit fingerprint · " + evidence.checkpoint);
      assert.deepEqual(evidence.panels.stable.soft_group_wins, {
        hard: 15,
        rotated: 22,
      });
      await action("newSeed");
      await p.waitForSelector("#answer:visible");
      assert.match(await p.innerText("#stamp"), /261227/);
      assert.match(await p.innerText("#why"), /17 calls.*5/);
      await action("fix");
      assert.match(await p.innerText("#case"), /fixed/);
      await action("break");
      assert.match(await p.innerText("#case"), /spoiled/);
      await grab("harm");
      await action("again");
      await p.locator("#mix button").first().click();
      await p.locator("#epochs button").first().click();
      await action("train");
      await p.waitForSelector("#answer:visible");
      assert.match(await p.innerText("#answer"), /identical/);
      await p.locator("#between summary").click();
      assert.ok(await p.isHidden("#findLoss"));
      assert.match(await p.innerText("#cutNote"), /no increase/);
      await p.locator("#between summary").click();
      await p.locator("#proof summary").click();
      assert.match(await p.innerText("#effort"), /256 updates/);
      assert.deepEqual(posts.at(-1), [
        base + "/api/forecast/teach",
        { seed: 261227, share: 0, passes: 1 },
      ]);
      await action("back");
      await p.fill("#seed", "-5");
      await action("train");
      assert.equal(posts.length, 3);
      assert.deepEqual(errs, []);
      // These two fixed samples require more than two decimal places.
      // Replaying 27.31% in the first one actually reverses the loss.
      await p.locator("#mix button").last().click();
      await p.locator("#epochs button").nth(2).click();
      for (const [seed, percent] of [
        ["734217", "27.3069%"],
        ["734223", "69.1468678697%"],
      ]) {
        await p.fill("#seed", seed);
        await action("train");
        await p.waitForSelector("#answer:visible");
        await p.locator("#between summary").click();
        await action("findLoss");
        assert.equal(await p.innerText("#cutLabel"), percent);
        assert.match(await p.innerText("#cutOutcome"), /extra points/);
        if (seed === "734217")
          assert.match(await p.innerText("#cutCount"), /12 fixed .* 29 broken/);
        assert.equal(
          await p.evaluate(() => document.documentElement.scrollWidth),
          w,
        );
        await action("back");
      }
      assert.deepEqual(errs, []);
      expected = true;
      await p.fill("#seed", "1");
      await p.route(base + "/api/forecast/teach", (r) =>
        r.fulfill({ status: 422, body: "{}" }),
      );
      await action("train");
      await p.waitForSelector("#error:visible");
      assert(!(await p.isVisible("#results")));
      assert(await p.isEnabled("#train"));
      console.log("pass", w, "expected capture warnings", warning);
      await p.close();
    }
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

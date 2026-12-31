// SPDX-License-Identifier: MIT
// Copyright 2026 the unkernel contributors
// The owner's kick of CPU 0 in worker mode (worker-shared.ts, SharedOwner #ring()),
// and readFrame() around a "frame-buffer" message on its way (worker-devices.ts, FrameClient):
//
//   node --test test/worker-shared.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import { FOURCC_XRGB8888, type DisplayMode } from "../js/core/display.ts";
import { Kernel } from "../js/core/kernel.ts";
import { WasiHost } from "../js/core/wasi.ts";
import { FrameClient } from "../js/core/worker-devices.ts";
import { newSharedControl, SharedOwner, SharedServer } from "../js/core/worker-shared.ts";
import type { FromWorker, ToWorker } from "../js/core/worker-protocol.ts";

const IDLE = 1; // the control block's word (worker-shared.ts)
const IPI_KICK = 1 << 27;
const IRQ_WORD = 8; // byte offset of CPU 0's pending word in the fake kernel memory

function owner(): { owner: SharedOwner; control: Int32Array; irq: Int32Array; posted: ToWorker[] } {
	const buffer = newSharedControl();
	const posted: ToWorker[] = [];
	const o = new SharedOwner(buffer, (msg) => posted.push(msg));
	const memory = new SharedArrayBuffer(64);
	o.kickThrough(memory, IRQ_WORD);
	return { owner: o, control: new Int32Array(buffer), irq: new Int32Array(memory, IRQ_WORD, 1), posted };
}

test("the kick bit is set only while the kernel runs, and kept with other bits", () => {
	const { owner: o, control, irq, posted } = owner();
	irq[0] = 1 << 24;
	o.resize(80, 24);
	assert.equal(irq[0], (1 << 24) | IPI_KICK);
	assert.deepEqual(posted, []);
	irq[0] = 0;
	Atomics.store(control, IDLE, 1); // waiting idle: a "kick" message instead
	o.resize(81, 24);
	assert.equal(irq[0], 0);
	assert.deepEqual(posted, [{ t: "kick" }]);
});

test("no kick bit after close(), and a late irq-share is ignored", () => {
	const { owner: o, irq } = owner();
	o.close();
	o.resize(80, 24);
	assert.equal(irq[0], 0);
	// Too short for a view at IRQ_WORD: taken, it would throw.
	assert.doesNotThrow(() => o.kickThrough(new SharedArrayBuffer(4), IRQ_WORD));
});

/** A FrameClient and the worker's SharedServer on a fake display; the worker's messages wait in `toOwner` until deliver(). */
function frames() {
	const buffer = newSharedControl();
	const toOwner: FromWorker[] = [], wants: number[] = [];
	const post = (msg: ToWorker) => { if (msg.t === "frame-want") wants.push(msg.id); };
	const client = new FrameClient(post, new SharedOwner(buffer, post));
	const server = new SharedServer(buffer, (msg) => toOwner.push(msg), () => {});
	const display = { mode: null as DisplayMode | null, stats: { attaches: 0, detaches: 0 }, pixels: () => pixels() };
	const pixels = () => new Uint8Array(display.mode!.stride * display.mode!.height).fill(display.mode!.width);
	server.attach({ kernel: { display, stats: { idles: 0, yields: 0, switches: 0 } } as unknown as Kernel, write() {}, resize() {}, evdev: undefined });
	return {
		client, server,
		/** The guest opens the display (null: closes it), as worker-serve.ts reports it. */
		setMode(width: number | null) {
			display.mode = width === null ? null : { width, height: 2, stride: width * 4, format: FOURCC_XRGB8888 };
			display.stats[display.mode ? "attaches" : "detaches"]++;
			server.onMode(display.mode);
			toOwner.push({ t: "display", mode: display.mode });
		},
		/** The worker answers "frame-want" messages, as worker-serve.ts does. */
		serveWants() {
			for (const id of wants.splice(0)) toOwner.push({ t: "frame", id, mode: display.mode, data: display.mode && pixels() });
		},
		/** The messages reach the owner, as in worker-host.ts. */
		deliver() {
			for (const m of toOwner.splice(0)) {
				if (m.t === "frame-buffer") client.adoptBuffer(m.buffer, m.cap);
				else if (m.t === "display") client.setMode(m.mode);
				else if (m.t === "frame") client.receive(m.id, m.mode, m.data);
				else if (m.t === "frame-ready") client.ready(m.id);
			}
		},
	};
}

/** What a read gave: "pending" if it was not answered. */
const settled = async (p: Promise<{ width: number; height: number; data: Uint8ClampedArray } | null>) => {
	const f = await Promise.race([p, new Promise<"pending">((r) => setImmediate(r, "pending"))]);
	return f && f !== "pending" ? [f.width, f.height, f.data[0]] : f;
};

test("readFrame() before the display's frame buffer arrived gives the frame, not null", async () => {
	const f = frames();
	f.setMode(4); // on its way: the owner asks by message
	const read = f.client.read();
	f.serveWants();
	f.deliver();
	f.server.poll();
	f.deliver();
	assert.deepEqual(await settled(read), [4, 2, 4]);
});

test("a later readFrame() answered through shared memory first does not end the earlier one with null", async () => {
	const f = frames();
	f.setMode(4);
	const first = f.client.read();
	f.deliver();
	const second = f.client.read();
	f.server.poll(); // before the worker's event loop takes the first one's message
	f.deliver();
	f.server.poll();
	f.deliver();
	assert.deepEqual([await settled(first), await settled(second)], [[4, 2, 4], [4, 2, 4]]);
});

test("readFrame() gives the frame when a larger display got no shared buffer meanwhile", async (t) => {
	const f = frames();
	f.setMode(4);
	f.deliver();
	const Shared = globalThis.SharedArrayBuffer;
	t.after(() => { globalThis.SharedArrayBuffer = Shared; });
	globalThis.SharedArrayBuffer = class { constructor() { throw new RangeError("no memory"); } } as never;
	f.setMode(8);
	globalThis.SharedArrayBuffer = Shared;
	const read = f.client.read();
	f.server.poll();
	f.deliver();
	f.serveWants();
	f.deliver();
	assert.deepEqual(await settled(read), [8, 2, 8]);
});

test("readFrame() gives null when no display is open, it closed meanwhile, or the kernel exited", async () => {
	const none = frames();
	const a = none.client.read();
	none.serveWants();
	none.deliver();
	assert.equal(await settled(a), null);

	const closed = frames();
	closed.setMode(4);
	const b = closed.client.read();
	closed.setMode(null);
	closed.serveWants();
	closed.deliver();
	closed.server.poll();
	closed.deliver();
	assert.equal(await settled(b), null);

	const exited = frames();
	exited.setMode(4);
	const c = exited.client.read();
	exited.serveWants();
	exited.deliver(); // asked again, through shared memory
	exited.client.close();
	assert.equal(await settled(c), null);
});

test("Kernel.watchIrqWord keeps a single Atomics.waitAsync waiter across host-woken idles, handles IPIs and releases on exit", async () => {
	const mod = new WebAssembly.Module(new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0]));
	const k = new Kernel({ module: mod, write: () => {}, log: () => {} });
	k.memory = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
	k.sharedMemory = true;
	k.irqAddr = 64;
	k.secondaries.push({ terminate() {} } as never);
	const i32 = k.i32();
	const idx = 64 >> 2;

	// 1. Repeated host-woken idles must NOT stack Atomics.waitAsync waiters on wasm_host_irqs.
	for (let i = 0; i < 200; i++) {
		let fired = false;
		const done = () => { fired = true; k.idleWake = null; k.clearIrqWatch(); };
		k.idleWake = done;
		k.watchIrqWord(done);
		k.wake();
		assert.equal(fired, true);
	}

	// 2. An IPI (Atomics.notify) wakes exactly 1 waiter and delivers the active idle callback.
	let woken = 0;
	const wait1 = new Promise<void>((resolve) => {
		const done = () => { woken++; k.idleWake = null; k.clearIrqWatch(); resolve(); };
		k.idleWake = done;
		k.watchIrqWord(done);
	});
	Atomics.store(i32, idx, 1);
	assert.equal(Atomics.notify(i32, idx), 1, "exactly one waiter should be armed");
	await wait1;
	assert.equal(woken, 1);

	// 3. When wasm_host_irqs is already non-zero, watchIrqWord wakes immediately via microtask.
	let immediate = false;
	const waitImm = new Promise<void>((resolve) => {
		k.watchIrqWord(() => { immediate = true; resolve(); });
	});
	await waitImm;
	assert.equal(immediate, true);

	// 4. Clearing the IRQ word and waiting again re-arms a fresh single waiter, which exit() notifies and releases.
	Atomics.store(i32, idx, 0);
	k.watchIrqWord(() => {});
	k.exit({ code: 0, reason: "test done", kind: "stopped" });
	await k.exited;
	assert.equal(Atomics.notify(i32, idx), 0, "exit() should have woken and released the armed waiter");
});

test("WasiHost.poll_oneoff fast path preserves event order, cancels shortWait on early wake, and wakes on SMP IPI", async () => {
	const mod = new WebAssembly.Module(new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0]));
	const k = new Kernel({ module: mod, write: () => {}, log: () => {} });
	k.memory = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
	k.sharedMemory = true;
	k.irqAddr = 64;
	k.secondaries.push({ terminate() {} } as never);
	const w = new WasiHost(k, { args: [], files: {} });
	const poll = (w.imports() as unknown as {
		poll_oneoff: { (inp: number, out: number, nsubs: number, nevents: number): number | Promise<number> };
	}).poll_oneoff;
	// Call the underlying JS function wrapped in WebAssembly.Suspending via a tiny Wasm wrapper.
	const dv = w.dv();
	const writeSub = (slot: number, userdata: bigint, tag: number, fdOrClock: number, timeout = 0n) => {
		const b = 128 + slot * 48;
		for (let i = 0; i < 48; i++) k.u8()[b + i] = 0;
		dv.setBigUint64(b, userdata, true);
		dv.setUint8(b + 8, tag);
		dv.setUint32(b + 16, fdOrClock, true);
		if (tag === 0) dv.setBigUint64(b + 24, timeout, true);
	};

	// Build a minimal Wasm module importing poll_oneoff so WebAssembly.Suspending can run via WebAssembly.promising.
	const str = (s: string) => [s.length, ...Buffer.from(s)];
	const sec = (id: number, body: number[]) => [id, body.length, ...body];
	const wasm = new WebAssembly.Module(Uint8Array.from([
		0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
		...sec(1, [1, 0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f]),
		...sec(2, [1, ...str("wasi_snapshot_preview1"), ...str("poll_oneoff"), 0x00, 0]),
		...sec(7, [1, ...str("call"), 0x00, 0]),
	]));
	const inst = new WebAssembly.Instance(wasm, { wasi_snapshot_preview1: { poll_oneoff: poll } });
	const callPoll = (WebAssembly as unknown as { promising(fn: unknown): (i: number, o: number, n: number, ne: number) => Promise<number> }).promising(inst.exports.call);

	// 1. Both [clock(0ns), stdin] ready: event 0 must be clock (userdata 11), event 1 stdin (userdata 22).
	k.sendInput(new Uint8Array([65, 66]));
	writeSub(0, 11n, 0, 1, 0n); // EVENTTYPE_CLOCK monotonic, 0ns
	writeSub(1, 22n, 1, 0);     // EVENTTYPE_FD_READ stdin
	assert.equal(await callPoll(128, 512, 2, 1024), 0);
	assert.equal(dv.getUint32(1024, true), 2);
	assert.equal(dv.getBigUint64(512, true), 11n);
	assert.equal(dv.getUint8(512 + 10), 0);
	assert.equal(dv.getBigUint64(544, true), 22n);
	assert.equal(dv.getUint8(544 + 10), 1);
	assert.equal(dv.getBigUint64(544 + 16, true), 2n);

	// Drain stdin and clear the console IRQ bit (as Linux's IRQ handler does before idling).
	w.readStdin(2048, 2);
	Atomics.store(k.i32(), 64 >> 2, 0);
	writeSub(0, 33n, 1, 0);
	writeSub(1, 44n, 0, 1, 2_000_000n); // 2 ms -> arms shortWait
	const pEarly = callPoll(128, 512, 2, 1024);
	queueMicrotask(() => k.wake());
	assert.equal(await pEarly, 0);
	assert.equal(dv.getUint32(1024, true), 0);

	// 2. [stdin, clock(60s)] wakes promptly on SMP IPI (Atomics.notify on wasm_host_irqs).
	writeSub(0, 55n, 1, 0);
	writeSub(1, 66n, 0, 1, 60_000_000_000n);
	const pIpi = callPoll(128, 512, 2, 1024);
	Atomics.store(k.i32(), 64 >> 2, 1);
	assert.equal(Atomics.notify(k.i32(), 64 >> 2), 1);
	assert.equal(await pIpi, 0);

	k.exit({ code: 0, reason: "test done", kind: "stopped" });
	await k.exited;
});

// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
// Guest Vulkan without a browser (vk/PROTOCOL.md, .agents/vk.md): VkHost
// (js/core/vk.ts) on a fake vsock with a fake renderer module and device:
// nothing loads before the first connection, each connection gets its own
// renderer connection, bytes go both ways, a close reaches the renderer; and
// the vsock ports the host listens on do not collide; the SPIR-V translator (js/core/vk-shader.ts) on test/vk/guest/double.comp
// when $KW_BUILD/vk/kwvk-naga.wasm exists (vk/build.sh naga).
//
//   node --test test/vk.test.ts
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { Conn, frame, readTexture, VkDeviceLost, type VkRenderer } from "../js/core/vk-host.ts";
import { decodeBinCmds } from "../js/core/vk-exec.ts";
import { loadVkShader } from "../js/core/vk-shader.ts";
import { prepareVk, startVk, VK_PORT, type VkGpuDevice, type VkModules } from "../js/core/vk.ts";
import type { Vsock, VsockConnection } from "../js/core/vsock.ts";
import { P9_PORT } from "../js/core/9p.ts";
import { CMD_PORT } from "../js/core/commands.ts";
import { GL_PORT } from "../js/core/gl.ts";
import { TTY_PORT } from "../js/core/tty.ts";
import { WASI_EXEC_PORT } from "../js/core/wasi-exec.ts";
import { VA_PORT } from "../js/core/va.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const build = process.env.KW_BUILD ? resolve(process.env.KW_BUILD) : join(root, "vendor/build");

/** A guest stream as the host sees it: `push` is what the guest sends, `sent` what the host wrote. */
function fakeConn() {
	let ctl!: ReadableStreamDefaultController<Uint8Array>;
	const sent: Uint8Array[] = [];
	let resetCalled = false;
	const conn = {
		localPort: VK_PORT,
		remotePort: 50000,
		readable: new ReadableStream<Uint8Array>({ start: (c) => void (ctl = c) }),
		writable: new WritableStream<Uint8Array | string>({ write: (b) => void sent.push(typeof b === "string" ? new TextEncoder().encode(b) : b) }),
		close() {},
		reset: () => void (resetCalled = true),
		closed: new Promise<"closed" | "reset">(() => {}),
	};
	return { conn: conn as unknown as VsockConnection, push: (b: Uint8Array) => ctl.enqueue(b), end: () => ctl.close(), sent, wasReset: () => resetCalled };
}

test("VkHost: lazy load, one renderer connection per stream, bytes both ways", async () => {
	let onConn: ((c: VsockConnection) => void) | undefined;
	let port = 0;
	const vsock = { listen: (p: number, h: (c: VsockConnection) => void) => ((port = p), (onConn = h), { close() {} }) } as unknown as Vsock;
	let loads = 0;
	const fed: string[] = [];
	let closes = 0;
	class FakeRenderer {
		opts: { device: unknown; shaders: unknown };
		constructor(opts: { device: unknown; shaders: unknown }) {
			this.opts = opts;
		}
		connect(send: (b: Uint8Array) => void) {
			return {
				feed: (b: Uint8Array) => {
					fed.push(new TextDecoder().decode(b));
					send(new TextEncoder().encode(`re:${new TextDecoder().decode(b)}`));
				},
				close: () => void closes++,
			};
		}
	}
	const modules: VkModules = { VkRenderer: FakeRenderer, loadVkShader: async () => ({ translate() {} }) };
	const device = { lost: new Promise(() => {}), features: [] } as unknown as VkGpuDevice;
	const logs: string[] = [];
	const prep = prepareVk({ device }, true, { shaderWasm: new URL("file:///none.wasm"), load: async () => (loads++, modules) }, (m) => logs.push(m));
	assert.ok(prep, logs.join("\n"));
	const host = startVk(prep, vsock, (m) => logs.push(m))!;
	assert.equal(port, VK_PORT);
	assert.match(await host.ready, new RegExp(`vsock port ${VK_PORT}`));
	assert.equal(host.status.state, "idle");
	assert.equal(loads, 0, "nothing loads before the first connection");

	const a = fakeConn(), b = fakeConn();
	onConn!(a.conn);
	onConn!(b.conn);
	a.push(new TextEncoder().encode("hello-a"));
	b.push(new TextEncoder().encode("hello-b"));
	assert.equal(await host.loaded, "WebGPU (vk.device)");
	for (let i = 0; i < 50 && fed.length < 2; i++) await new Promise((r) => setTimeout(r, 10));
	assert.equal(loads, 1, "one load for both connections");
	assert.deepEqual(fed.sort(), ["hello-a", "hello-b"]);
	assert.equal(new TextDecoder().decode(a.sent[0]), "re:hello-a");
	assert.equal(new TextDecoder().decode(b.sent[0]), "re:hello-b");
	assert.equal(host.stats.connections, 2);
	a.end();
	for (let i = 0; i < 50 && closes < 1; i++) await new Promise((r) => setTimeout(r, 10));
	assert.equal(closes, 1);
	assert.equal(host.stats.connections, 1);
	assert.equal(host.stats.opened, 2);
	assert.equal(host.status.state, "ready");
	host.shutdown();
	assert.ok(b.wasReset(), "shutdown resets the open connections");
});

test("VkHost: a stream the renderer ends is closed after its last frame (the reason) is written", async () => {
	let onConn: ((c: VsockConnection) => void) | undefined;
	const vsock = { listen: (_p: number, h: (c: VsockConnection) => void) => ((onConn = h), { close() {} }) } as unknown as Vsock;
	class FakeRenderer {
		connect(send: (b: Uint8Array) => void, close?: () => void) {
			return {
				// a lost device: the {"lost"} frame, then the close, at once
				feed: () => {
					send(new TextEncoder().encode('{"r":0,"lost":"why"}'));
					close?.();
				},
				close() {},
			};
		}
	}
	const modules: VkModules = { VkRenderer: FakeRenderer, loadVkShader: async () => ({ translate() {} }) };
	const device = { lost: new Promise(() => {}), features: [] } as unknown as VkGpuDevice;
	const prep = prepareVk({ device }, true, { shaderWasm: new URL("file:///none.wasm"), load: async () => modules }, () => {});
	const host = startVk(prep, vsock, () => {})!;
	const a = fakeConn();
	const order: string[] = [];
	// writes complete a tick late, as the vsock's do once the guest gives credit
	(a.conn as unknown as { writable: WritableStream }).writable = new WritableStream({ write: () => new Promise((r) => setTimeout(() => (order.push("written"), r(undefined)), 5)) });
	(a.conn as unknown as { close(): void }).close = () => void order.push("closed");
	onConn!(a.conn);
	a.push(new Uint8Array([1]));
	for (let i = 0; i < 50 && !order.includes("closed"); i++) await new Promise((r) => setTimeout(r, 10));
	assert.deepEqual(order, ["written", "closed"]);
	host.shutdown();
});

test("VkHost: a lost device cuts its programs off, the next one gets a new device and renderer", async () => {
	let onConn: ((c: VsockConnection) => void) | undefined;
	const vsock = { listen: (_p: number, h: (c: VsockConnection) => void) => ((onConn = h), { close() {} }) } as unknown as Vsock;
	const renderers: { onLost: (i: object) => void; closers: (() => void)[] }[] = [];
	class FakeRenderer {
		onLost: (i: object) => void;
		closers: (() => void)[] = [];
		stats = { presents: 0 };
		constructor(opts: { onLost: (i: object) => void }) {
			this.onLost = opts.onLost;
			renderers.push(this);
		}
		connect(_send: (b: Uint8Array) => void, close?: () => void) {
			this.closers.push(close!);
			return { feed: () => void this.stats.presents++, close() {} };
		}
	}
	let devices = 0;
	const adapter = { features: [], limits: { maxBindGroups: 4 }, info: { vendor: "fake" },
		requestDevice: async () => (devices++, { lost: new Promise(() => {}), features: [] }) };
	const nav = globalThis.navigator as unknown as Record<string, unknown>;
	Object.defineProperty(nav, "gpu", { value: { requestAdapter: async () => adapter }, configurable: true });
	try {
		const modules: VkModules = { VkRenderer: FakeRenderer, loadVkShader: async () => ({}) };
		const logs: string[] = [];
		const host = startVk(prepareVk(true, true, { shaderWasm: new URL("file:///x"), load: async () => modules }, (m) => logs.push(m)), vsock, (m) => logs.push(m))!;
		const a = fakeConn();
		let closedA = false;
		(a.conn as unknown as { close(): void }).close = () => void (closedA = true);
		onConn!(a.conn);
		a.push(new Uint8Array([1]));
		await host.loaded;
		for (let i = 0; i < 50 && !renderers[0]?.closers.length; i++) await new Promise((r) => setTimeout(r, 10));
		assert.equal(host.stats.renderer?.presents, 1, "the renderer's counters are in vm.vk.stats");
		// the renderer fails and closes its streams, then reports the loss
		renderers[0]!.closers[0]!();
		assert.ok(closedA, "a stream the renderer ended is closed towards the guest");
		renderers[0]!.onLost({ reason: "destroyed", message: "test" });
		assert.equal(host.status.state, "lost");
		assert.equal(host.stats.losses, 1);
		assert.equal(host.stats.renderer, null);
		assert.ok(logs.some((l) => /device was lost/.test(l)));
		const b = fakeConn();
		onConn!(b.conn);
		for (let i = 0; i < 50 && renderers.length < 2; i++) await new Promise((r) => setTimeout(r, 10));
		assert.equal(renderers.length, 2, "a new renderer for the next program");
		assert.equal(devices, 2, "on a new device");
		assert.equal(host.status.state, "ready");
		host.shutdown();
	} finally {
		delete nav.gpu;
	}
});

test("prepareVk: ignored with a log line without WebGPU or a renderer", () => {
	const logs: string[] = [];
	assert.equal(prepareVk(true, true, { shaderWasm: new URL("file:///x"), load: async () => ({}) as VkModules }, (m) => logs.push(m)), undefined);
	assert.match(logs.pop()!, /no WebGPU/);
	assert.equal(prepareVk({ device: {} as VkGpuDevice }, true, undefined, (m) => logs.push(m)), undefined);
	assert.match(logs.pop()!, /bundles no Vulkan renderer/);
	assert.equal(prepareVk(true, false, undefined, (m) => logs.push(m)), undefined);
	assert.match(logs.pop()!, /needs the vsock device/);
});

test("the host's vsock ports are distinct", () => {
	// the page's Wayland relay (web/src/wayland.ts) is read from its source: it imports browser-only modules
	const wayland = Number(/export const WAYLAND_PORT = (\d+)/.exec(readFileSync(join(root, "web/src/wayland.ts"), "utf8"))?.[1]);
	const ports: Record<string, number> = { P9_PORT, GL_PORT, CMD_PORT, WASI_EXEC_PORT, TTY_PORT, VK_PORT, VA_PORT, WAYLAND_PORT: wayland };
	assert.ok(wayland > 0, "WAYLAND_PORT in web/src/wayland.ts");
	const seen = new Map<number, string>();
	for (const [name, port] of Object.entries(ports)) {
		assert.ok(!seen.has(port), `${name} and ${seen.get(port)} are both vsock port ${port}`);
		seen.set(port, name);
	}
});

const wasm = join(build, "vk/kwvk-naga.wasm");
test("the translator: a compute shader to WGSL", { skip: !existsSync(wasm) && `no ${wasm} (vk/build.sh naga)` }, async () => {
	const words = [...readFileSync(join(root, "test/vk/guest/double_comp.h"), "utf8").matchAll(/0x[0-9a-f]{8}/gi)].map((m) => Number(m[0]));
	assert.equal(words[0], 0x07230203, "SPIR-V magic");
	const t = await loadVkShader(pathToFileURL(wasm));
	const r = t.translate(new Uint8Array(new Uint32Array(words).buffer), { stage: "compute", entryPoint: "main" });
	assert.match(r.wgsl, /@compute/);
	assert.match(r.wgsl, /@workgroup_size\(64/);
	const bnd = r.bindings.find((x) => x.set === 0 && x.binding === 0);
	assert.ok(bnd, JSON.stringify(r.bindings));
	assert.equal(bnd.kind, "storage");
	assert.throws(() => t.translate(new Uint8Array(16), { stage: "compute", entryPoint: "main" }));
});

test("readTexture: the staging buffer is destroyed when mapAsync fails, and rows are packed on a retry", async () => {
	const events: string[] = [];
	const error = new Error("map rejected");
	// 1x2 texels of 4 bytes: each row padded to 256 bytes in the staging buffer.
	const mapped = new Uint8Array(512);
	mapped.set([1, 2, 3, 4]);
	mapped.set([5, 6, 7, 8], 256);
	const texture = {};
	let fail = true;
	const dev = {
		createBuffer({ size }: { size: number }) {
			assert.equal(size, mapped.length);
			return {
				async mapAsync() {
					events.push("map");
					if (fail) throw error;
				},
				getMappedRange: () => mapped.buffer,
				unmap: () => events.push("unmap"),
				destroy: () => events.push("destroy"),
			};
		},
		createCommandEncoder: () => ({
			copyTextureToBuffer(src: { texture: object }, dst: { bytesPerRow: number }, extent: number[]) {
				assert.equal(src.texture, texture);
				assert.equal(dst.bytesPerRow, 256);
				assert.deepEqual(extent, [1, 2, 1]);
			},
			finish: () => ({}),
		}),
		queue: { submit: () => events.push("submit") },
	};
	const c = { dev } as unknown as Conn;
	const img = { tex: texture, info: { bpb: 4 } };
	await assert.rejects(readTexture(c, img, 0, 0, 1, 2), error);
	assert.deepEqual(events.splice(0), ["submit", "map", "destroy"]);
	fail = false;
	assert.deepEqual(await readTexture(c, img, 0, 0, 1, 2), Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8));
	assert.deepEqual(events, ["submit", "map", "unmap", "destroy"]);
});

test("Conn.feed: frames in any chunking give the same messages, with pointer prefixes stripped", async () => {
	const big = new Uint8Array((1 << 20) + 5).map((_, i) => i * 7);
	const cases: { json: unknown; want?: unknown; bin?: Uint8Array }[] = [
		{ json: { op: "sync", r: 1 } },
		{ json: { op: "a", pStages: [{ pName: "main", stage: 1 }, null, { x: { ppData: [1, 2] } }], p: 1, pp: 2, pipeline: 3 },
			want: { op: "a", stages: [{ name: "main", stage: 1 }, null, { x: { data: [1, 2] } }], p: 1, pp: 2, pipeline: 3 } },
		{ json: { op: "b", text: '"pName' }, bin: new Uint8Array([1, 2, 3]) },
		{ json: { op: "writeBuffer", offset: 0 }, bin: big },
		{ json: { op: "c", [`p${"L".repeat(100)}`]: 1 }, want: { op: "c", [`l${"L".repeat(99)}`]: 1 } },
	];
	// a key written with an escape, which only the parsed JSON shows
	const escaped = frame({ op: "d", QQQQQQName: 1 });
	escaped.set(new TextEncoder().encode("\\u0070Name"), new TextDecoder().decode(escaped).indexOf("QQQQQQName"));
	const stream = Buffer.concat([...cases.map((c) => frame(c.json, c.bin)), escaped, frame({ op: "end" })]);
	const want = [...cases.map((c) => [c.want ?? c.json, c.bin ?? new Uint8Array(0)]), [{ op: "d", name: 1 }, new Uint8Array(0)], [{ op: "end" }, new Uint8Array(0)]];
	for (const size of [stream.length, 65536, 4099, 7]) {
		const got: unknown[] = [];
		const c = new Conn({ device: {}, log: (l: string) => assert.fail(l) } as unknown as VkRenderer, () => {}, 1);
		c.run = async (msg, bin) => void got.push([msg, bin]);
		for (let i = 0; i < stream.length; i += size) {
			// the caller may reuse its chunk, a Node Buffer too
			const chunk = Buffer.from(stream.subarray(i, i + size));
			c.feed(chunk);
			chunk.fill(0xff);
		}
		await c.chain;
		assert.deepEqual(got, want, `chunks of ${size} bytes`);
	}
});

test("decodeBinCmds: all binary opcodes, zero-copy payloads, signed fields and errors", () => {
	const chunks: Uint8Array[] = [];
	const push = (n: number, fill: (dv: DataView, u8: Uint8Array) => void) => {
		const b = new Uint8Array(n);
		fill(new DataView(b.buffer), b);
		chunks.push(b);
	};
	const u64 = (dv: DataView, off: number, v: bigint) => {
		dv.setUint32(off, Number(v & 0xffffffffn), true);
		dv.setUint32(off + 4, Number(v >> 32n), true);
	};
	// 0: BIN_JSON
	const jBytes = new TextEncoder().encode('{"c":"vkCmdPipelineBarrier","srcStageMask":1}');
	push(5 + jBytes.length, (dv, b) => {
		b[0] = 0;
		dv.setUint32(1, jBytes.length, true);
		b.set(jBytes, 5);
	});
	// 1: BIN_BIND_PIPELINE
	push(6, (dv, b) => {
		b[0] = 1;
		b[1] = 1;
		dv.setUint32(2, 42, true);
	});
	// 2: BIN_BIND_DSETS
	push(14 + 3 * 4, (dv, b) => {
		b[0] = 2;
		b[1] = 0;
		dv.setUint32(2, 1, true);
		dv.setUint32(6, 2, true);
		dv.setUint32(10, 1, true);
		dv.setUint32(14, 10, true);
		dv.setUint32(18, 11, true);
		dv.setUint32(22, 256, true);
	});
	// 3: BIN_PUSH_CONSTANTS
	push(9 + 4, (dv, b) => {
		b[0] = 3;
		dv.setUint32(1, 16, true);
		dv.setUint32(5, 4, true);
		b.set([0xde, 0xad, 0xbe, 0xef], 9);
	});
	// 4: BIN_DISPATCH
	push(13, (dv, b) => {
		b[0] = 4;
		dv.setUint32(1, 8, true);
		dv.setUint32(5, 4, true);
		dv.setUint32(9, 2, true);
	});
	// 5: BIN_DRAW
	push(17, (dv, b) => {
		b[0] = 5;
		dv.setUint32(1, 3, true);
		dv.setUint32(5, 1, true);
		dv.setUint32(9, 0, true);
		dv.setUint32(13, 2, true);
	});
	// 6: BIN_DRAW_INDEXED (negative vertexOffset)
	push(21, (dv, b) => {
		b[0] = 6;
		dv.setUint32(1, 36, true);
		dv.setUint32(5, 2, true);
		dv.setUint32(9, 6, true);
		dv.setInt32(13, -12, true);
		dv.setUint32(17, 4, true);
	});
	// 7: BIN_COPY_BUFFER
	push(13 + 24, (dv, b) => {
		b[0] = 7;
		dv.setUint32(1, 7, true);
		dv.setUint32(5, 8, true);
		dv.setUint32(9, 1, true);
		u64(dv, 13, 64n);
		u64(dv, 21, 128n);
		u64(dv, 29, 1024n);
	});
	// 8: BIN_UPDATE_BUFFER
	push(17 + 4, (dv, b) => {
		b[0] = 8;
		dv.setUint32(1, 9, true);
		u64(dv, 5, 32n);
		dv.setUint32(13, 4, true);
		b.set([1, 2, 3, 4], 17);
	});
	// 9: BIN_FILL_BUFFER (VK_WHOLE_SIZE)
	push(25, (dv, b) => {
		b[0] = 9;
		dv.setUint32(1, 9, true);
		u64(dv, 5, 0n);
		u64(dv, 13, 0xffffffffffffffffn);
		dv.setUint32(21, 0x12345678, true);
	});
	// 10: BIN_BIND_VERTEX_BUFFERS
	push(9 + 12, (dv, b) => {
		b[0] = 10;
		dv.setUint32(1, 0, true);
		dv.setUint32(5, 1, true);
		dv.setUint32(9, 5, true);
		u64(dv, 13, 4096n);
	});
	// 11: BIN_BIND_INDEX_BUFFER
	push(17, (dv, b) => {
		b[0] = 11;
		dv.setUint32(1, 6, true);
		u64(dv, 5, 16n);
		dv.setUint32(13, 1, true);
	});
	// 12: BIN_SET_VIEWPORT (negative height for VK_KHR_maintenance1)
	push(9 + 24, (dv, b) => {
		b[0] = 12;
		dv.setUint32(1, 0, true);
		dv.setUint32(5, 1, true);
		dv.setFloat32(9, 0, true);
		dv.setFloat32(13, 480, true);
		dv.setFloat32(17, 640, true);
		dv.setFloat32(21, -480, true);
		dv.setFloat32(25, 0, true);
		dv.setFloat32(29, 1, true);
	});
	// 13: BIN_SET_SCISSOR (negative x/y)
	push(9 + 16, (dv, b) => {
		b[0] = 13;
		dv.setUint32(1, 0, true);
		dv.setUint32(5, 1, true);
		dv.setInt32(9, -4, true);
		dv.setInt32(13, -8, true);
		dv.setUint32(17, 640, true);
		dv.setUint32(21, 480, true);
	});
	// 14: BIN_END_RENDER_PASS
	push(1, (_dv, b) => {
		b[0] = 14;
	});

	// Decode from a subarray with a non-zero byteOffset to exercise DataView/subarray indexing.
	const packed = Buffer.concat([Buffer.from([0xaa, 0xbb, 0xcc]), ...chunks]);
	const view = new Uint8Array(packed.buffer, packed.byteOffset + 3, packed.byteLength - 3);
	const cmds = decodeBinCmds(view);
	assert.equal(cmds.length, 15);
	assert.deepEqual(cmds[0], { c: "vkCmdPipelineBarrier", srcStageMask: 1 });
	assert.deepEqual(cmds[1], { c: "vkCmdBindPipeline", pipelineBindPoint: 1, pipeline: 42 });
	assert.deepEqual(cmds[2], { c: "vkCmdBindDescriptorSets", pipelineBindPoint: 0, firstSet: 1, descriptorSets: [10, 11], dynamicOffsets: [256] });
	assert.equal(cmds[3].c, "vkCmdPushConstants");
	assert.equal(cmds[3].offset, 16);
	assert.ok(cmds[3].values instanceof Uint8Array);
	assert.equal(cmds[3].values.buffer, view.buffer, "zero-copy subarray for push constants");
	assert.deepEqual([...cmds[3].values], [0xde, 0xad, 0xbe, 0xef]);
	assert.deepEqual(cmds[4], { c: "vkCmdDispatch", groupCountX: 8, groupCountY: 4, groupCountZ: 2 });
	assert.deepEqual(cmds[5], { c: "vkCmdDraw", vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 2 });
	assert.deepEqual(cmds[6], { c: "vkCmdDrawIndexed", indexCount: 36, instanceCount: 2, firstIndex: 6, vertexOffset: -12, firstInstance: 4 });
	assert.deepEqual(cmds[7], { c: "vkCmdCopyBuffer", srcBuffer: 7, dstBuffer: 8, regions: [{ srcOffset: 64, dstOffset: 128, size: 1024 }] });
	assert.equal(cmds[8].c, "vkCmdUpdateBuffer");
	assert.equal(cmds[8].dstBuffer, 9);
	assert.equal(cmds[8].dstOffset, 32);
	assert.ok(cmds[8].data instanceof Uint8Array);
	assert.equal(cmds[8].data.buffer, view.buffer, "zero-copy subarray for update buffer");
	assert.deepEqual([...cmds[8].data], [1, 2, 3, 4]);
	assert.equal(cmds[9].c, "vkCmdFillBuffer");
	assert.equal(cmds[9].dstBuffer, 9);
	assert.equal(cmds[9].dstOffset, 0);
	assert.ok(cmds[9].size >= 2 ** 52, "VK_WHOLE_SIZE decodes as whole");
	assert.equal(cmds[9].data, 0x12345678);
	assert.deepEqual(cmds[10], { c: "vkCmdBindVertexBuffers", firstBinding: 0, buffers: [5], offsets: [4096] });
	assert.deepEqual(cmds[11], { c: "vkCmdBindIndexBuffer", buffer: 6, offset: 16, indexType: 1 });
	assert.deepEqual(cmds[12], { c: "vkCmdSetViewport", firstViewport: 0, viewports: [{ x: 0, y: 480, width: 640, height: -480, minDepth: 0, maxDepth: 1 }] });
	assert.deepEqual(cmds[13], { c: "vkCmdSetScissor", firstScissor: 0, scissors: [{ offset: { x: -4, y: -8 }, extent: { width: 640, height: 480 } }] });
	assert.deepEqual(cmds[14], { c: "vkCmdEndRenderPass" });

	assert.deepEqual(decodeBinCmds(new Uint8Array(0)), []);
	assert.throws(() => decodeBinCmds(new Uint8Array([4, 1, 0, 0])), VkDeviceLost);
	assert.throws(() => decodeBinCmds(new Uint8Array([99])), VkDeviceLost);
});

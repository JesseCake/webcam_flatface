"""Off-screen OpenGL: textures the unwrapped mesh and blends live with scan.

Images are kept top-row-first throughout; the shaders flip y so that no CPU
flips are needed.  Must be created and used on a single thread.
"""
from __future__ import annotations

import cv2
import moderngl
import numpy as np

MESH_VS = """#version 330
in vec2 pos; in vec2 uv; in float depth; in float facing;
out vec2 v_uv; out float v_facing;
void main() {
    gl_Position = vec4(pos.x, -pos.y, 1.0 - 2.0 * depth, 1.0);
    v_uv = uv; v_facing = facing;
}"""
MESH_FS = """#version 330
uniform sampler2D tex; uniform bool use_alpha; uniform float sharpen;
in vec2 v_uv; in float v_facing; out vec4 color;
vec3 cubic(vec2 uv) {  // Catmull-Rom: crisper than bilinear when enlarging
    vec2 size = vec2(textureSize(tex, 0)), p = uv * size - 0.5, f = fract(p), b = floor(p);
    vec3 sum = vec3(0.0);
    for (int j = -1; j <= 2; j++) for (int i = -1; i <= 2; i++) {
        vec2 d = abs(vec2(i, j) - f);
        vec2 w = mix(((-0.5 * d + 2.5) * d - 4.0) * d + 2.0, (1.5 * d - 2.5) * d * d + 1.0, vec2(lessThan(d, vec2(1.0))));
        sum += texture(tex, (b + vec2(i, j) + 0.5) / size).rgb * w.x * w.y;
    }
    return sum;
}
void main() {
    vec4 c = texture(tex, v_uv);
    if (!use_alpha) {
        vec2 px = 1.5 / vec2(textureSize(tex, 0));
        vec3 around = (texture(tex, v_uv + vec2(px.x, 0)).rgb + texture(tex, v_uv - vec2(px.x, 0)).rgb
                     + texture(tex, v_uv + vec2(0, px.y)).rgb + texture(tex, v_uv - vec2(0, px.y)).rgb) / 4.0;
        vec3 sharp = cubic(v_uv);
        // Limited so that edges do not grow halos.
        c.rgb = clamp(sharp + clamp(sharpen * (sharp - around), -0.08, 0.08), 0.0, 1.0);
    }
    vec2 m = smoothstep(0.0, 0.01, v_uv) * smoothstep(0.0, 0.01, 1.0 - v_uv);
    color = vec4(c.rgb, use_alpha ? c.a : max(v_facing, 0.0) * m.x * m.y);
}"""
QUAD_VS = """#version 330
out vec2 uv;
void main() {
    uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}"""
COMP_FS = """#version 330
uniform sampler2D live; uniform sampler2D scan; uniform sampler2D gain; uniform float cut;
in vec2 uv; out vec4 color;
void main() {
    vec4 l = texture(live, uv), s = texture(scan, uv);
    float wl = smoothstep(cut, cut + 0.26, l.a) + 0.002;
    float ws = (1.0 - smoothstep(cut, cut + 0.26, l.a)) * s.a;
    vec3 sc = clamp(s.rgb * texture(gain, uv).rgb * 4.0, 0.0, 1.0);
    color = vec4((l.rgb * wl + sc * ws) / (wl + ws), 1.0);
}"""


def match_gain(live: np.ndarray, live_w: np.ndarray, ref: np.ndarray, ref_w: np.ndarray) -> np.ndarray:
    """Smooth per-channel gain that makes ref look lit like live.

    Estimated where both are trustworthy and extrapolated everywhere else.
    """
    w = (np.clip((live_w - 0.4) / 0.3, 0, 1) * ref_w)[..., None].astype(np.float32)
    if w.sum() < 5:
        return np.ones_like(live, dtype=np.float32)

    def spread(x):
        n = x.shape[0]
        return (cv2.GaussianBlur(x, (0, 0), n * 0.08, borderType=cv2.BORDER_CONSTANT)
                + 0.02 * cv2.GaussianBlur(x, (0, 0), n * 0.3, borderType=cv2.BORDER_CONSTANT)
                + 1e-4 * x.mean((0, 1)))

    num, den = spread(w * live.astype(np.float32)), spread(w * ref.astype(np.float32))
    return np.clip(num / np.maximum(den, 1e-6), 0.35, 2.8)


class Renderer:
    def __init__(self, size: int):
        try:
            self.ctx = moderngl.create_standalone_context(backend="egl")
        except Exception:
            self.ctx = moderngl.create_standalone_context()
        self.size = size
        c = self.ctx
        self.mesh = c.program(MESH_VS, MESH_FS)
        self.comp = c.program(QUAD_VS, COMP_FS)
        self.quad = c.vertex_array(self.comp, [])
        self.live, self.live_fbo = self._target()
        self.scan, self.scan_fbo = self._target()
        self.out = c.texture((size, size), 3, alignment=1)
        self.out_fbo = c.framebuffer([self.out])
        self.level = max(int(np.log2(size / 45)), 0)
        n = max(size >> self.level, 1)
        self.gain_tex = c.texture((n, n), 3, dtype="f1", alignment=1)
        self.gain = np.ones((n, n, 3), np.float32)
        self.atlas = c.texture((size, size), 4)
        self.has_scan = False
        self.frame_tex = self.vbo = self.ibo = self.vao = None

    def _target(self):
        s = (self.size, self.size)
        tex = self.ctx.texture(s, 4)
        return tex, self.ctx.framebuffer([tex], self.ctx.depth_renderbuffer(s))

    def set_mesh(self, tris: np.ndarray, n_verts: int) -> None:
        self.vbo = self.ctx.buffer(reserve=n_verts * 6 * 4, dynamic=True)
        self.ibo = self.ctx.buffer(tris.astype("i4").tobytes())
        self.vao = self.ctx.vertex_array(
            self.mesh, [(self.vbo, "2f 2f 1f 1f", "pos", "uv", "depth", "facing")], self.ibo)

    def set_atlas(self, rgba: np.ndarray | None) -> None:
        self.has_scan = rgba is not None
        self.atlas.write((rgba if rgba is not None
                          else np.zeros((self.size, self.size, 4), np.uint8)).tobytes())

    def upload_frame(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if self.frame_tex is None or self.frame_tex.size != (w, h):
            self.frame_tex = self.ctx.texture((w, h), 3, alignment=1)
            self.frame_tex.repeat_x = self.frame_tex.repeat_y = False
        self.frame_tex.write(np.ascontiguousarray(frame))

    def _draw(self, fbo, tex, pos, uv, depth, facing, use_alpha, sharpen=0.0) -> None:
        self.vbo.write(np.c_[pos, uv, depth, facing].astype("f4").tobytes())
        fbo.use()
        self.ctx.enable(moderngl.DEPTH_TEST)
        fbo.clear(0, 0, 0, 0, depth=1.0)
        tex.use(0)
        self.mesh["use_alpha"] = use_alpha
        self.mesh["sharpen"] = sharpen
        self.vao.render()
        self.ctx.disable(moderngl.DEPTH_TEST)

    def _uv(self, px: np.ndarray) -> np.ndarray:
        return px / self.frame_tex.size

    def unwrap(self, layout, px, depth, facing) -> np.ndarray:
        """Current camera frame unwrapped to the given layout; alpha = facing."""
        self._draw(self.live_fbo, self.frame_tex, layout, self._uv(px), depth, facing, False)
        return np.frombuffer(self.live.read(), np.uint8).reshape(self.size, self.size, 4)

    def _small(self, tex) -> np.ndarray:
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)  # building switches this on
        n = self.gain.shape[0]
        return np.frombuffer(tex.read(level=self.level), np.uint8).reshape(n, n, 4) / 255.0

    def render(self, layout, neutral_layout, px, depth, facing, yaw=0.0) -> np.ndarray:
        self._draw(self.live_fbo, self.frame_tex, layout, self._uv(px), depth, facing, False, 0.8)
        scan_uv = np.c_[neutral_layout[:, 0] + 1, 1 - neutral_layout[:, 1]] / 2
        self._draw(self.scan_fbo, self.atlas, layout, scan_uv, depth, facing, True)
        if self.has_scan:
            l, s = self._small(self.live), self._small(self.scan)
            g = match_gain(l[..., :3], l[..., 3], s[..., :3], s[..., 3])
            self.gain += 0.2 * (g - self.gain)
        self.gain_tex.write(np.clip(self.gain * 63.75, 0, 255).astype(np.uint8).tobytes())
        # Facing the camera, live detail is good almost to the cheeks' edge.  On a
        # turned head those same angles are the silhouette, so lean on the scan.
        self.comp["cut"] = 0.22 + 0.23 * float(np.clip((abs(yaw) - 8) / 17, 0, 1))
        self.out_fbo.use()
        for i, (name, tex) in enumerate((("live", self.live), ("scan", self.scan), ("gain", self.gain_tex))):
            tex.use(i)
            self.comp[name] = i
        self.quad.render(moderngl.TRIANGLES, vertices=3)
        return np.frombuffer(self.out.read(alignment=1), np.uint8).reshape(self.size, self.size, 3)

    def close(self) -> None:
        self.ctx.release()

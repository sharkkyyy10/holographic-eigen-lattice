import {
  BufferAttribute,
  BufferGeometry,
  Color,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  PerspectiveCamera,
  Scene,
  ShaderMaterial,
  WebGLRenderer,
} from "three";

const vertexShader = /* glsl */ `
  attribute vec3 aColor;
  varying vec3 vNormal;
  varying vec3 vView;
  varying float vHeight;
  varying vec3 vColor;
  void main() {
    vColor = aColor;
    vec4 world = modelMatrix * vec4(position, 1.0);
    vec4 view = viewMatrix * world;
    vNormal = normalize(normalMatrix * normal);
    vView = normalize(-view.xyz);
    vHeight = world.y;
    gl_Position = projectionMatrix * view;
  }
`;

const fragmentShader = /* glsl */ `
  uniform float uTime;
  uniform float uScan;
  uniform vec3 uAccent;
  uniform float uUseColor;
  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vView;
  varying float vHeight;
  vec3 palette(float t) {
    return 0.5 + 0.5 * cos(6.28318 * (vec3(1.0) * t + vec3(0.0, 0.33, 0.67)));
  }
  void main() {
    vec3 n = normalize(vNormal);
    if (!gl_FrontFacing) n = -n;
    float facing = abs(dot(n, normalize(vView)));
    float fresnel = pow(1.0 - facing, 2.0);
    vec3 irid = palette(fresnel * 0.9 + vHeight * 0.35 + uTime * 0.03);
    vec3 base = mix(uAccent, irid, 0.55) * (0.35 + 0.65 * facing);
    float lines = 0.82 + 0.18 * smoothstep(0.2, 0.8, sin(vHeight * 160.0 - uTime * 3.0 * uScan));
    vec3 color = base * lines + fresnel * vec3(0.55, 0.6, 1.0);
    color = mix(color, vColor * (0.35 + 0.65 * facing) + 0.25 * fresnel, uUseColor);
    gl_FragColor = vec4(color, 1.0);
  }
`;

export interface HologramOptions {
  canvas: HTMLCanvasElement;
  animate: boolean;
}

/** A three.js view of one mesh whose vertex positions can be swapped or morphed. */
export class Hologram {
  private readonly renderer: WebGLRenderer;
  private readonly scene = new Scene();
  private readonly camera = new PerspectiveCamera(32, 1, 0.01, 100);
  private readonly material: ShaderMaterial;
  private readonly lineMaterial = new LineBasicMaterial({ color: new Color("#ffd166") });
  private mesh: Mesh | null = null;
  private lines: LineSegments | null = null;
  private from: Float32Array | null = null;
  private to: Float32Array | null = null;
  private morphStart = 0;
  private morphMs = 450;
  private angle = 0.6;
  private last = 0;
  private running = false;
  animate: boolean;

  constructor(opts: HologramOptions) {
    this.animate = opts.animate;
    this.renderer = new WebGLRenderer({ canvas: opts.canvas, antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(new Color("#1F2328"));
    this.material = new ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: {
        uTime: { value: 0 },
        uScan: { value: opts.animate ? 1 : 0 },
        uAccent: { value: new Color("#5B5BD6") },
        uUseColor: { value: 0 },
      },
    });
    this.camera.position.set(0, 0.35, 3.1);
    this.camera.lookAt(0, 0, 0);
  }

  /** Replace the mesh. Positions are normalised to the unit ball around the origin. */
  setMesh(faces: Uint32Array, positions: Float32Array, creases: Uint32Array): void {
    if (this.mesh) {
      this.scene.remove(this.mesh);
      this.mesh.geometry.dispose();
    }
    if (this.lines) {
      this.scene.remove(this.lines);
      this.lines.geometry.dispose();
    }
    const geom = new BufferGeometry();
    geom.setAttribute("position", new BufferAttribute(positions.slice(), 3));
    geom.setIndex(new BufferAttribute(faces, 1));
    geom.setAttribute("aColor", new BufferAttribute(new Float32Array(positions.length), 3));
    geom.computeVertexNormals();
    this.mesh = new Mesh(geom, this.material);
    this.scene.add(this.mesh);
    const lineGeom = new BufferGeometry();
    lineGeom.setAttribute("position", geom.getAttribute("position"));
    lineGeom.setIndex(new BufferAttribute(creases, 1));
    this.lines = new LineSegments(lineGeom, this.lineMaterial);
    this.lines.visible = false;
    this.scene.add(this.lines);
    this.from = null;
    this.to = null;
    this.resize();
    this.render(performance.now());
  }

  /** Per-vertex RGB colours (0..1), or null for the hologram shader. */
  setColors(colors: Float32Array | null): void {
    if (!this.mesh) return;
    if (colors) {
      this.mesh.geometry.setAttribute("aColor", new BufferAttribute(colors, 3));
    }
    this.material.uniforms.uUseColor = { value: colors ? 1 : 0 };
    this.render(performance.now());
  }

  showCreases(on: boolean): void {
    if (this.lines) this.lines.visible = on;
    this.render(performance.now());
  }

  /** Morph to new positions (instantly when animation is off). */
  morphTo(target: Float32Array): void {
    if (!this.mesh) return;
    const attr = this.mesh.geometry.getAttribute("position") as BufferAttribute;
    this.from = (attr.array as Float32Array).slice();
    this.to = target;
    this.morphStart = performance.now();
    if (!this.animate) this.applyMorph(1);
    this.render(performance.now());
    this.start();
  }

  private applyMorph(t: number): void {
    if (!this.mesh || !this.from || !this.to) return;
    const attr = this.mesh.geometry.getAttribute("position") as BufferAttribute;
    const arr = attr.array as Float32Array;
    const k = t * t * (3 - 2 * t);
    for (let i = 0; i < arr.length; i++) {
      const a = this.from[i] ?? 0;
      arr[i] = a + ((this.to[i] ?? 0) - a) * k;
    }
    attr.needsUpdate = true;
    this.mesh.geometry.computeVertexNormals();
    if (t >= 1) {
      this.from = null;
      this.to = null;
    }
  }

  resize(): void {
    const canvas = this.renderer.domElement;
    const w = canvas.clientWidth || 640;
    const h = canvas.clientHeight || 400;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.last = performance.now();
    requestAnimationFrame((t) => this.frame(t));
  }

  private frame(now: number): void {
    const dt = Math.min(0.05, (now - this.last) / 1000);
    this.last = now;
    if (this.from && this.to) this.applyMorph(Math.min(1, (now - this.morphStart) / this.morphMs));
    if (this.animate) this.angle += dt * 0.35;
    this.render(now);
    if (this.animate || this.from) requestAnimationFrame((t) => this.frame(t));
    else this.running = false;
  }

  render(now: number): void {
    this.material.uniforms.uTime = { value: this.animate ? now / 1000 : 0 };
    const objs = [this.mesh, this.lines];
    for (const o of objs) if (o) o.rotation.y = this.angle;
    this.renderer.render(this.scene, this.camera);
  }
}

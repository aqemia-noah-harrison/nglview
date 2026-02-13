/**
 * anywidget-compatible ESM module for NGL Viewer.
 *
 * Exports a `render({ model, el })` function that anywidget calls to
 * mount the NGL Stage into the provided DOM element.
 *
 * Adapted from widget_ngl.ts — removes jQuery, ipywidgets child-widget
 * creation, and NGL sidebar GUI.  Keeps all core NGL functionality:
 * loading structures, updating coordinates, representations, picking,
 * camera sync, shapes/buffers, image export, etc.
 */

import * as NGL from "ngl";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const UUID_CHARS =
  "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz".split("");

function generateUUID(): string {
  const u = new Array(36);
  let rnd = 0;
  let r: number;
  for (let i = 0; i < 36; i++) {
    if (i === 8 || i === 13 || i === 18 || i === 23) {
      u[i] = "-";
    } else if (i === 14) {
      u[i] = "4";
    } else {
      if (rnd <= 0x02) rnd = (0x2000000 + (Math.random() * 0x1000000)) | 0;
      r = rnd & 0xf;
      rnd = rnd >> 4;
      u[i] = UUID_CHARS[i === 19 ? (r & 0x3) | 0x8 : r];
    }
  }
  return u.join("");
}

function decode_base64(base64: string): ArrayBuffer {
  const chars =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  let bufferLength = base64.length * 0.75;
  const len = base64.length;
  let p = 0;

  if (base64[len - 1] === "=") {
    bufferLength--;
    if (base64[len - 2] === "=") bufferLength--;
  }

  const arraybuffer = new ArrayBuffer(bufferLength);
  const bytes = new Uint8Array(arraybuffer);

  for (let i = 0; i < len; i += 4) {
    const e1 = chars.indexOf(base64[i]);
    const e2 = chars.indexOf(base64[i + 1]);
    const e3 = chars.indexOf(base64[i + 2]);
    const e4 = chars.indexOf(base64[i + 3]);
    bytes[p++] = (e1 << 2) | (e2 >> 4);
    bytes[p++] = ((e2 & 15) << 4) | (e3 >> 2);
    bytes[p++] = ((e3 & 3) << 6) | (e4 & 63);
  }
  return arraybuffer;
}

// ---------------------------------------------------------------------------
// NGLController — mirrors the per-view state of widget_ngl.ts's NGLView
// ---------------------------------------------------------------------------

class NGLController {
  model: any;
  el: HTMLElement;
  stage: any;
  container: HTMLElement;
  uuid: string;
  ngl_view_id: string;
  comp_uuids: string[] = [];
  _ngl_focused: number = 0;
  _synced_model_ids: string[] = [];
  _synced_repr_model_ids: string[] = [];
  _receivedCustomLoadFile = false;
  _archiveReplayScheduled = false;
  _archiveReplayCompleted = false;
  pickingInfoEl: HTMLElement;

  // For player
  playerContainer: HTMLElement | null = null;
  playBtn: HTMLButtonElement | null = null;
  slider: HTMLInputElement | null = null;
  _playInterval: any = null;

  constructor(model: any, el: HTMLElement) {
    this.model = model;
    this.el = el;
    this.uuid = generateUUID();
    this.ngl_view_id = this.uuid;

    // Set NGL version
    model.set("_ngl_version", (NGL as any).Version);
    model.save_changes();

    this._synced_model_ids = model.get("_synced_model_ids") || [];
    this._synced_repr_model_ids = model.get("_synced_repr_model_ids") || [];

    if (this.isEmbedded()) {
      this._handleEmbedBeforeStage();
    }

    this.createStage();
    this.createPickingInfo();
    this.handlePicking();
    this.handleSignals();
    this.handleMessage();
    this.createPlayer();
    this.createFullscreenBtn();
    this.finalizeDisplay();
  }

  // -- Stage --

  isEmbedded(): boolean {
    return this.model.get("_ngl_serialize") || false;
  }

  createStage() {
    const stageParams = {
      ...this.model.get("_ngl_full_stage_parameters"),
    };
    if (!("backgroundColor" in stageParams)) {
      stageParams["backgroundColor"] = "white";
    }

    const width = this.model.get("_view_width") || "100%";
    const height = this.model.get("_view_height") || "400px";

    // Match ipywidgets frontend behavior: construct Stage first, then
    // append its viewer container to the host element.
    this.stage = new (NGL as any).Stage(undefined);
    this.container = this.stage.viewer.container as HTMLElement;
    this.el.appendChild(this.container);
    this.container.style.position = "relative";
    this.container.style.overflow = "hidden";
    this.container.style.width = width;
    this.container.style.height = height;
    this.stage.setParameters(stageParams);
    this.patchMouseObserverForShadowDOM();

    // Use ResizeObserver to keep NGL in sync with container size
    const ro = new ResizeObserver(() => {
      this.stage.handleResize();
    });
    ro.observe(this.el);

    if (this.isEmbedded()) {
      this.handleEmbed();
    } else {
      this.requestUpdateStageParameters();
      this.serialize_camera_orientation();
    }
  }

  /**
   * Fix NGL mouse interaction inside Shadow DOM (e.g. marimo).
   *
   * NGL's MouseObserver attaches mouse/wheel/touch listeners on `document`
   * and every handler gates on `event.target === this.domElement` (the canvas).
   * Inside a Shadow DOM, events that cross the shadow boundary get *retargeted*
   * so event.target becomes the shadow host — never the canvas.  Every event
   * therefore fails the target check and is silently dropped.
   *
   * Fix: remove NGL's document-level listeners and re-attach them directly on
   * the canvas.  Events originating on the canvas will then have the correct
   * target without crossing any shadow boundary.
   */
  patchMouseObserverForShadowDOM() {
    const mo = this.stage.mouseObserver;
    if (!mo) return;

    const canvas = mo.domElement as HTMLElement;
    if (!canvas) return;

    // Ensure pointer events flow through to the canvas
    this.el.style.setProperty("pointer-events", "auto", "important");
    this.container.style.setProperty("pointer-events", "auto", "important");
    canvas.style.setProperty("pointer-events", "auto", "important");
    canvas.style.touchAction = "none";
    this.container.style.touchAction = "none";

    const opts: AddEventListenerOptions = { passive: false };

    // The bound handler references stored on the MouseObserver instance
    const handlers: Array<[string, EventListener]> = [
      ["mousewheel",         mo._onMousewheel],
      ["wheel",              mo._onMousewheel],
      ["MozMousePixelScroll", mo._onMousewheel],
      ["mousemove",          mo._onMousemove],
      ["mousedown",          mo._onMousedown],
      ["mouseup",            mo._onMouseup],
      ["contextmenu",        mo._onContextmenu],
      ["touchstart",         mo._onTouchstart],
      ["touchend",           mo._onTouchend],
      ["touchmove",          mo._onTouchmove],
    ];

    for (const [event, handler] of handlers) {
      // Remove from document (where NGL attached them)
      document.removeEventListener(event, handler);
      // Re-attach on the canvas itself.  Events will have
      // target === canvas, satisfying NGL's internal checks.
      canvas.addEventListener(event, handler, opts);
    }
  }

  setSize(width: string, height: string) {
    if (width) this.container.style.width = width;
    if (height) this.container.style.height = height;
    this.stage.handleResize();
  }

  handleResize() {
    const width = this.el.clientWidth + "px";
    const height = this.el.clientHeight + "px";
    this.setSize(width, height);
  }

  // -- Picking --

  createPickingInfo() {
    this.pickingInfoEl = document.createElement("div");
    Object.assign(this.pickingInfoEl.style, {
      position: "absolute",
      top: "5%",
      left: "3%",
      backgroundColor: "white",
      padding: "2px 5px",
      opacity: "0.7",
      fontSize: "12px",
      pointerEvents: "none",
    });
    this.container.appendChild(this.pickingInfoEl);
  }

  handlePicking() {
    this.stage.signals.clicked.add((pd: any) => {
      if (!pd) return;
      this.model.set("picked", {});
      this.model.save_changes();

      const pd2: any = {};
      let pickingText = "";

      if (pd.atom) {
        pd2.atom1 = pd.atom.toObject();
        pd2.atom1.name = pd.atom.qualifiedName();
        pickingText = "Atom: " + pd2.atom1.name;
      } else if (pd.bond) {
        pd2.bond = pd.bond.toObject();
        pd2.atom1 = pd.bond.atom1.toObject();
        pd2.atom1.name = pd.bond.atom1.qualifiedName();
        pd2.atom2 = pd.bond.atom2.toObject();
        pd2.atom2.name = pd.bond.atom2.qualifiedName();
        pickingText =
          "Bond: " + pd2.atom1.name + " - " + pd2.atom2.name;
      }
      if (pd.instance) pd2.instance = pd.instance;

      for (let i = 0; i < this.stage.compList.length; i++) {
        if (this.stage.compList[i].uuid === pd.component.uuid) {
          pd2.component = i;
        }
      }

      this.model.set("picked", pd2);
      this.model.save_changes();
      this.pickingInfoEl.textContent = pickingText;
    });
  }

  // -- Signals --

  handleSignals() {
    const container = this.stage.viewer.container;
    const that = this;

    container.addEventListener(
      "mouseover",
      () => { that._ngl_focused = 1; that.mouseOverDisplay(true); },
      false
    );
    container.addEventListener(
      "mouseout",
      () => { that._ngl_focused = 0; that.mouseOverDisplay(false); },
      false
    );
    container.addEventListener(
      "contextmenu",
      (e: Event) => { e.stopPropagation(); e.preventDefault(); },
      true
    );

    this.stage.signals.componentAdded.add((component: any) => {
      this.comp_uuids.push(component.uuid);
      const len = this.stage.compList.length;
      this.model.set("n_components", len);
      this.model.save_changes();

      const comp = this.stage.compList[len - 1];
      comp.signals.representationRemoved.add(() => this.request_repr_dict());
      comp.signals.representationAdded.add((repr: any) => {
        this.request_repr_dict();
        repr.signals.parametersChanged.add(() => this.request_repr_dict());
      });
    });

    this.stage.signals.componentRemoved.add((component: any) => {
      const cindex = this.comp_uuids.indexOf(component.uuid);
      this.comp_uuids.splice(cindex, 1);
      this.model.set("n_components", this.stage.compList.length);
      this.model.save_changes();
    });

    this.stage.signals.parametersChanged.add(() => {
      this.requestUpdateStageParameters();
    });

    this.stage.viewerControls.signals.changed.add(() => {
      setTimeout(() => this.serialize_camera_orientation(), 100);
    });
  }

  // -- Messages --

  handleMessage() {
    this.model.on("msg:custom", (msg: any, buffers: any) => {
      // anywidget passes buffers as second arg
      if (buffers && buffers.length) {
        msg.buffers = buffers;
      }
      this.on_msg(msg);
    });
  }

  async on_msg(msg: any) {
    if (msg.type === "call_method") {
      await this.handleCallMethod(msg);
    } else if (msg.type === "base64_single") {
      this.handleBase64Single(msg.data);
    } else if (msg.type === "binary_single") {
      this.handleBinarySingle(msg);
    } else if (msg.type === "movie_image_data") {
      this.handleMovieMaking(msg.render_params);
    } else if (msg.type === "get") {
      this.handleGetRequest(msg.data);
    }
  }

  async handleCallMethod(msg: any) {
    const new_args = msg.args.slice();
    new_args.push(msg.kwargs);

    if (
      msg.methodName === "addRepresentation" &&
      msg.reconstruc_color_scheme
    ) {
      msg.kwargs.color = this.addColorScheme(
        msg.kwargs.color,
        msg.kwargs.color_label
      );
    }

    switch (msg.target) {
      case "Stage":
        await this.handleStageMethod(msg, new_args);
        break;
      case "Viewer":
        this.stage.viewer[msg.methodName].apply(this.stage.viewer, new_args);
        break;
      case "viewerControls":
        this.stage.viewerControls[msg.methodName].apply(
          this.stage.viewerControls,
          new_args
        );
        break;
      case "compList": {
        const component = this.stage.compList[msg.component_index];
        component[msg.methodName].apply(component, new_args);
        break;
      }
      case "Widget":
        (this as any)[msg.methodName].apply(this, new_args);
        break;
      case "Representation": {
        const component = this.stage.compList[msg.component_index];
        const repr = component.reprList[msg.repr_index];
        repr[msg.methodName].apply(repr, new_args);
        break;
      }
      default:
        console.log("Unknown target: " + msg.target);
        break;
    }
  }

  async handleStageMethod(msg: any, new_args: any[]) {
    if (msg.methodName === "removeComponent") {
      const component = this.stage.compList[msg.args[0]];
      this.stage.removeComponent(component);
    } else if (msg.methodName === "loadFile") {
      this._receivedCustomLoadFile = true;
      await this._handleStageLoadFile(msg);
    } else {
      this.stage[msg.methodName].apply(this.stage, new_args);
    }
  }

  // -- Coordinate updates --

  updateCoordinates(coordinates: ArrayBuffer, model_index: number) {
    const component = this.stage.compList[model_index];
    if (coordinates && component) {
      const coords = new Float32Array(coordinates);
      (component as any).structure.updatePosition(coords);
      component.updateRepresentations({ position: true });
    }
  }

  updateCoordinatesFromDict(cdict: any, frame_index: number) {
    const keys = Object.keys(cdict).filter((k) => k !== "n_frames");
    for (const key of keys) {
      const traj_index = parseInt(key, 10);
      const coordinates = decode_base64(cdict[traj_index][frame_index]);
      if (coordinates && coordinates.byteLength > 0) {
        this.updateCoordinates(coordinates, traj_index);
      }
    }
  }

  handleBase64Single(coordinatesDict: any) {
    const keys = Object.keys(coordinatesDict);
    for (const key of keys) {
      const traj_index = parseInt(key, 10);
      const coordinates = decode_base64(coordinatesDict[traj_index]);
      if (coordinates && coordinates.byteLength > 0) {
        this.updateCoordinates(coordinates, traj_index);
      }
    }
  }

  handleBinarySingle(msg: any) {
    const coordinateMeta = msg.data;
    const keys = Object.keys(coordinateMeta);
    for (let i = 0; i < keys.length; i++) {
      const traj_index = parseInt(keys[i], 10);
      let buffer: ArrayBuffer;
      if (msg.buffers[i] instanceof ArrayBuffer) {
        buffer = msg.buffers[i];
      } else if (msg.buffers[i] instanceof DataView) {
        buffer = msg.buffers[i].buffer;
      } else {
        // Uint8Array or similar
        buffer = msg.buffers[i].buffer || msg.buffers[i];
      }
      const coordinates = new Float32Array(buffer);
      if (coordinates.byteLength > 0) {
        this.updateCoordinates(coordinates.buffer, traj_index);
      }
    }
    if (msg.movie_making) {
      this.handleMovieMaking(msg.render_params);
    }
  }

  // -- File loading --

  _getLoadFilePromise(msg: any): Promise<any> {
    const args0 = msg.args[0];
    if (args0.type === "blob") {
      let blob: Blob;
      if (args0.binary) {
        const decoded = decode_base64(args0.data);
        blob = new Blob([decoded], { type: "application/octet-binary" });
      } else {
        blob = new Blob([args0.data], { type: "text/plain" });
      }
      return this.stage.loadFile(blob, msg.kwargs);
    } else {
      return this.stage.loadFile(args0.data, msg.kwargs);
    }
  }

  async _handleStageLoadFile(msg: any) {
    await this._getLoadFilePromise(msg);
    this._handleLoadFileFinished();
  }

  _handleLoadFileFinished() {
    this.model.send({ type: "async_message", data: "ok" });
  }

  // -- Embed --

  _handleEmbedBeforeStage() {
    const ngl_color_dict = this.model.get("_ngl_color_dict") || {};
    for (const label in ngl_color_dict) {
      if (!(NGL as any).ColormakerRegistry.hasScheme(label)) {
        this.addColorScheme(ngl_color_dict[label], label);
      }
    }
  }

  async handleEmbed() {
    const ngl_msg_archive = this.model.get("_ngl_msg_archive") || [];
    const ngl_stage_params = this.model.get("_ngl_full_stage_parameters") || {};
    const camera_orientation = this.model.get("_camera_orientation") || [];

    if (
      Object.keys(ngl_stage_params).length === 0 &&
      camera_orientation.length === 0
    ) {
      for (const msg of ngl_msg_archive) {
        await this.on_msg(msg);
      }
      return;
    }

    const loadfile_list: Promise<any>[] = [];
    for (const archivedMsg of ngl_msg_archive) {
      if (archivedMsg.methodName === "loadFile") {
        // Do not mutate archived messages in-place.
        const msg = {
          ...archivedMsg,
          kwargs: { ...(archivedMsg.kwargs || {}) },
        };
        if (msg.kwargs && msg.kwargs.defaultRepresentation) {
          msg.kwargs.defaultRepresentation = false;
        }
        loadfile_list.push(this._getLoadFilePromise(msg));
      }
    }

    await Promise.all(loadfile_list);
    this.stage.setParameters(ngl_stage_params);
    this.set_camera_orientation(camera_orientation);

    for (const msg of ngl_msg_archive) {
      if (msg.fire_embed) {
        await this.on_msg(msg);
      }
    }

    this._set_representation_from_repr_dict(
      this.model.get("_ngl_repr_dict")
    );
    this.handleResize();
  }

  async replayArchiveForInteractive() {
    const ngl_msg_archive = this.model.get("_ngl_msg_archive") || [];
    if (!ngl_msg_archive.length) return;
    for (const msg of ngl_msg_archive) {
      await this.on_msg(msg);
    }
  }

  // -- Representations --

  request_repr_dict() {
    const repr_dict = this.getReprDictFrontEnd();
    this.model.send({
      type: "request_repr_dict",
      data: repr_dict,
    });
  }

  getReprDictFrontEnd(): any {
    const repr_dict: any = {};
    for (let i = 0; i < this.stage.compList.length; i++) {
      const comp = this.stage.compList[i];
      repr_dict[i] = {};
      for (let j = 0; j < comp.reprList.length; j++) {
        const repr = comp.reprList[j];
        repr_dict[i][j] = {
          type: repr.name,
          params: repr.repr.getParameters(),
        };
      }
    }
    return repr_dict;
  }

  set_representation_from_backend() {
    const repr_dict = this.model.get("_ngl_repr_dict");
    this._set_representation_from_repr_dict(repr_dict);
  }

  _set_representation_from_repr_dict(repr_dict: any) {
    const compList = this.stage.compList;
    if (compList.length > 0) {
      for (const index in repr_dict) {
        const comp = compList[index];
        if (!comp) continue;
        comp.removeAllRepresentations();
        const reprlist = repr_dict[index];
        for (const j in reprlist) {
          const repr = reprlist[j];
          if (repr) {
            comp.addRepresentation(repr.type, repr.params);
          }
        }
      }
    }
  }

  setVisibilityForRepr(
    component_index: number,
    repr_index: number,
    value: boolean
  ) {
    const component = this.stage.compList[component_index];
    const repr = component.reprList[repr_index];
    if (repr) repr.setVisibility(value);
  }

  removeRepresentation(component_index: number, repr_index: number) {
    const component = this.stage.compList[component_index];
    const repr = component.reprList[repr_index];
    if (repr) component.removeRepresentation(repr);
  }

  removeRepresentationsByName(repr_name: string, component_index: number) {
    const component = this.stage.compList[component_index];
    if (component) {
      component.reprList.forEach((repr: any) => {
        if (repr.name === repr_name) {
          component.removeRepresentation(repr);
        }
      });
    }
  }

  updateRepresentationsByName(
    repr_name: string,
    component_index: number,
    params: any
  ) {
    const component = this.stage.compList[component_index];
    if (component) {
      component.reprList.forEach((repr: any) => {
        if (repr.name === repr_name) {
          repr.setParameters(params);
          this.request_repr_dict();
        }
      });
    }
  }

  // -- Camera --

  serialize_camera_orientation() {
    const m = this.stage.viewerControls.getOrientation();
    this.model.set("_camera_orientation", m.elements);
    this.model.save_changes();
  }

  set_camera_orientation(orientation: number[]) {
    if (orientation && orientation.length > 0) {
      this.stage.viewerControls.orient(orientation);
      this.serialize_camera_orientation();
    }
  }

  // -- Stage parameters --

  requestUpdateStageParameters() {
    const updated_params = this.stage.getParameters();
    this.model.set("_ngl_full_stage_parameters", updated_params);
    this.model.save_changes();
  }

  requestReprParameters(component_index: number, repr_index: number) {
    const comp = this.stage.compList[component_index];
    const repr = comp.reprList[repr_index];
    const msg = repr.repr.getParameters();
    if (msg) {
      msg["name"] = repr.name;
      this.model.send({ type: "repr_parameters", data: msg });
    }
  }

  requestFrame() {
    this.model.send({ type: "request_frame", data: "frame" });
  }

  setParameters(parameters: any) {
    this.stage.setParameters(parameters);
    const updated_params = this.stage.getParameters();
    this.model.send({ type: "stage_parameters", data: updated_params });
  }

  // -- Shapes & Buffers --

  addShape(name: string, shapes: any[]) {
    const shape = new (NGL as any).Shape(name);
    const shape_dict: any = {
      sphere: shape.addSphere,
      ellipsoid: shape.addEllipsoid,
      cylinder: shape.addCylinder,
      cone: shape.addCone,
      mesh: shape.addMesh,
      arrow: shape.addArrow,
      text: shape.addText,
      label: shape.addText,
      tetrahedron: shape.addTetrahedron,
      octahedron: shape.addOctahedron,
      torus: shape.addTorus,
    };
    for (const item of shapes) {
      const shape_type = item[0];
      const params = item.slice(1);
      const func = shape_dict[shape_type];
      func.apply(shape, params);
    }
    const shapeComp = this.stage.addComponentFromObject(shape);
    if (shapeComp) {
      shapeComp.addRepresentation("buffer", {});
    }
  }

  addBuffer(name: string, kwargs: any) {
    const class_dict: any = {
      arrow: (NGL as any).ArrowBuffer,
      box: (NGL as any).BoxBuffer,
      cone: (NGL as any).ConeBuffer,
      cylinder: (NGL as any).CylinderBuffer,
      ellipsoid: (NGL as any).EllipsoidBuffer,
      octahedron: (NGL as any).OctahedronBuffer,
      sphere: (NGL as any).SphereBuffer,
      text: (NGL as any).TextBuffer,
      tetrahedron: (NGL as any).TetrahedronBuffer,
      torus: (NGL as any).TorusBuffer,
    };
    const params: any = {};
    for (const key in kwargs) {
      params[key] = new Float32Array(kwargs[key]);
    }
    const shape = new (NGL as any).Shape("shape");
    const BufferClass = class_dict[name];
    const buffer = new BufferClass(params);
    shape.addBuffer(buffer);
    const shapeComp = this.stage.addComponentFromObject(shape);
    if (shapeComp) {
      shapeComp.addRepresentation("buffer", {});
    }
  }

  // -- Color --

  addColorScheme(args: any, label: string): string {
    const id = (NGL as any).ColormakerRegistry.addSelectionScheme(args, label);
    const scheme = (NGL as any).ColormakerRegistry.userSchemes[id];
    (NGL as any).ColormakerRegistry.removeScheme(id);
    (NGL as any).ColormakerRegistry.add(label, scheme);
    return label;
  }

  // -- Replace structure --

  async replaceStructure(structure: any) {
    const blob = new Blob([structure.data], { type: "text/plain" });
    const params = structure.params || {};
    params.ext = structure.ext;
    params.defaultRepresentation = false;
    const comp = this.stage.compList[0];
    const representations = comp.reprList.slice();
    const old_orientation = this.stage.viewerControls.getOrientation();
    const component = await this.stage.loadFile(blob, params);
    this.stage.viewerControls.orient(old_orientation);
    representations.forEach((repr: any) => {
      if (component) {
        component.addRepresentation(repr.name, repr.repr.getParameters());
      }
    });
    this.stage.removeComponent(comp);
    this._handleLoadFileFinished();
  }

  superpose(
    cindex0: number,
    cindex1: number,
    align: boolean,
    sele0: string,
    sele1: string
  ) {
    const component0 = this.stage.compList[cindex0];
    const component1 = this.stage.compList[cindex1];
    component1.superpose(component0, align, sele0, sele1);
  }

  // -- Image export --

  async _downloadImage(filename: string, params: any) {
    const blob = await this.stage.makeImage(params);
    (NGL as any).download(blob, filename);
  }

  async _exportImage(wid: string, params: any) {
    const blob = await this.stage.makeImage(params);
    const reader = new FileReader();
    reader.onload = () => {
      const arr_str = (reader.result as string).replace(
        "data:image/png;base64,",
        ""
      );
      this.model.send({ data: arr_str, type: "image_data", ID: wid });
      this.model.send({ type: "async_message", data: "ok" });
    };
    reader.readAsDataURL(blob);
  }

  async handleMovieMaking(render_params: any) {
    const blob = await this.stage.makeImage(render_params);
    const reader = new FileReader();
    reader.onload = () => {
      const arr_str = (reader.result as string).replace(
        "data:image/png;base64,",
        ""
      );
      this.model.send({ data: arr_str, type: "movie_image_data" });
      this.model.send({ type: "async_message", data: "ok" });
    };
    reader.readAsDataURL(blob);
  }

  // -- Misc --

  executeCode(code: string) {
    eval(code);
  }

  setSyncRepr(model_ids: string[]) {
    this._synced_repr_model_ids = model_ids;
  }

  setSyncCamera(model_ids: string[]) {
    this._synced_model_ids = model_ids;
  }

  handleGetRequest(data: string) {
    if (data === "camera") {
      this.model.send(JSON.stringify(this.stage.viewer.camera));
    } else if (data === "parameters") {
      this.model.send(JSON.stringify(this.stage.parameters));
    }
  }

  // -- Player (pure DOM, no ipywidgets) --

  createPlayer() {
    const maxFrame = this.model.get("max_frame") || 0;
    if (maxFrame <= 0) return;

    const pc = document.createElement("div");
    Object.assign(pc.style, {
      position: "absolute",
      zIndex: "100",
      bottom: "5%",
      left: "10%",
      opacity: "0.7",
      display: "none",
      alignItems: "center",
      gap: "4px",
      background: "rgba(255,255,255,0.6)",
      borderRadius: "4px",
      padding: "4px 8px",
    });

    const btn = document.createElement("button");
    btn.textContent = "\u25B6";
    btn.style.cursor = "pointer";
    btn.style.border = "none";
    btn.style.background = "transparent";
    btn.style.fontSize = "16px";

    const sl = document.createElement("input");
    sl.type = "range";
    sl.min = "0";
    sl.max = String(maxFrame);
    sl.value = String(this.model.get("frame") || 0);
    sl.style.width = "120px";

    pc.appendChild(btn);
    pc.appendChild(sl);
    this.container.appendChild(pc);
    this.playerContainer = pc;
    this.playBtn = btn;
    this.slider = sl;

    // Slider -> model
    sl.addEventListener("input", () => {
      this.model.set("frame", parseInt(sl.value, 10));
      this.model.save_changes();
    });

    // Model -> slider
    this.model.on("change:frame", () => {
      sl.value = String(this.model.get("frame"));
    });

    // Model -> max
    this.model.on("change:max_frame", () => {
      sl.max = String(this.model.get("max_frame"));
      if (!this.model.get("max_frame")) {
        pc.style.display = "none";
      }
    });

    // Play/pause
    btn.addEventListener("click", () => {
      if (this._playInterval) {
        clearInterval(this._playInterval);
        this._playInterval = null;
        btn.textContent = "\u25B6";
      } else {
        btn.textContent = "\u23F8";
        this._playInterval = setInterval(() => {
          let frame = this.model.get("frame") + 1;
          if (frame > this.model.get("max_frame")) frame = 0;
          this.model.set("frame", frame);
          this.model.save_changes();
        }, 100);
      }
    });
  }

  createFullscreenBtn() {
    const btn = document.createElement("button");
    btn.innerHTML = "&#x26F6;"; // fullscreen icon
    Object.assign(btn.style, {
      position: "absolute",
      zIndex: "100",
      top: "5%",
      right: "5%",
      opacity: "0.3",
      width: "35px",
      background: "white",
      border: "none",
      cursor: "pointer",
      fontSize: "18px",
      display: "none",
    });
    btn.addEventListener("click", () => {
      this.stage.toggleFullscreen();
    });
    this.container.appendChild(btn);

    // Show/hide on hover is handled via mouseOverDisplay
    (this as any)._fullscreenBtn = btn;
  }

  mouseOverDisplay(visible: boolean) {
    const display = visible ? "flex" : "none";
    if (this.playerContainer && this.model.get("max_frame") > 0) {
      this.playerContainer.style.display = display;
    }
    if ((this as any)._fullscreenBtn) {
      (this as any)._fullscreenBtn.style.display = visible ? "block" : "none";
    }
  }

  finalizeDisplay() {
    this.model.send({ type: "request_loaded", data: true });
    const state_params = this.stage.getParameters();
    this.model.set("_ngl_original_stage_parameters", state_params);
    this.model.save_changes();

    if (!this.isEmbedded() && this.stage.compList.length < this.model.get("n_components")) {
      this.handleEmbed();
    }

    // anywidget fallback: if backend->frontend custom messages are not delivered,
    // replay archived messages once so initial structures still load.
    if (!this.isEmbedded() && !this._archiveReplayScheduled) {
      this._archiveReplayScheduled = true;
      setTimeout(() => {
        const archived = this.model.get("_ngl_msg_archive") || [];
        if (
          !this._receivedCustomLoadFile &&
          this.stage.compList.length === 0 &&
          archived.length > 0 &&
          !this._archiveReplayCompleted
        ) {
          this._archiveReplayCompleted = true;
          this.replayArchiveForInteractive();
        }
      }, 800);
    }

    const ngl_view_ids = this.model.get("_ngl_view_id") || [];
    ngl_view_ids.push(this.ngl_view_id);
    this.model.send({ type: "updateIDs", data: ngl_view_ids });
  }

  dispose() {
    if (this._playInterval) {
      clearInterval(this._playInterval);
      this._playInterval = null;
    }
    if (this.stage) {
      // NGL's dispose calls mouseObserver.dispose() which removes document
      // listeners.  Our patched canvas-level listeners are cleaned up when
      // the canvas element is removed from the DOM.
      this.stage.dispose();
    }
  }
}

// ---------------------------------------------------------------------------
// anywidget entry point
// ---------------------------------------------------------------------------

function render({ model, el }: { model: any; el: HTMLElement }) {
  const ctrl = new NGLController(model, el);
  return () => ctrl.dispose();
}

export default { render };

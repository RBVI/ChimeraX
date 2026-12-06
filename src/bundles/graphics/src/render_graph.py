"""
Composable render graph for ChimeraX scene rendering.

The render graph replaces the monolithic _draw_scene method with an ordered
list of RenderPass objects.  Each pass declares when it should run (enabled)
and what it does (execute).  The graph splits passes into two phases:

  pre_view  — run once per frame (shadow map generation)
  per_view  — run once per camera view (stereo left/right, cubemap faces)

Adding a new post-processing effect (SSAO, bloom, …) is just inserting a
new pass object at the right position.
"""


class ResourcePool:
    """Named GPU resource cache owned by the RenderGraph.

    Passes create resources using backend-specific code, then store them
    here by name.  The pool tracks dimensions so passes can detect when a
    resize is needed without inspecting the GPU object itself.
    """

    __slots__ = ('_entries',)

    def __init__(self):
        self._entries = {}   # name → (resource, width, height)

    def get(self, name):
        """Return the resource stored under *name*, or None."""
        entry = self._entries.get(name)
        return entry[0] if entry is not None else None

    def put(self, name, resource, *, width=0, height=0):
        """Store *resource* under *name* with optional dimensions."""
        self._entries[name] = (resource, width, height)

    def needs_resize(self, name, width, height):
        """True if *name* is absent or has different dimensions."""
        entry = self._entries.get(name)
        if entry is None:
            return True
        return entry[1] != width or entry[2] != height

    def remove(self, name):
        """Remove and return the resource (caller deletes GPU object)."""
        entry = self._entries.pop(name, None)
        return entry[0] if entry is not None else None

    def clear(self):
        """Remove all entries.  Does NOT delete GPU objects."""
        self._entries.clear()


class PassContext:
    """Mutable state bag passed to every render pass."""

    __slots__ = (
        'renderer', 'camera', 'view',
        'camera_position', 'view_num',
        'opaque_drawings', 'transparent_drawings',
        'highlight_drawings', 'on_top_drawings',
        'shadow_enabled', 'multishadow_enabled',
        # Subsystem state detected once, used by multiple passes.
        'offscreen', 'offscreen_started', 'silhouette',
        # Persistent resource pool (lives on the RenderGraph).
        'resources',
    )

    def __init__(self, *, renderer, camera, view,
                 opaque_drawings, transparent_drawings,
                 highlight_drawings, on_top_drawings):
        self.renderer = renderer
        self.camera = camera
        self.view = view
        self.camera_position = None   # Set per-view by RenderGraph
        self.view_num = 0

        self.opaque_drawings = opaque_drawings
        self.transparent_drawings = transparent_drawings
        self.highlight_drawings = highlight_drawings
        self.on_top_drawings = on_top_drawings

        self.shadow_enabled = False
        self.multishadow_enabled = False

        # Resolved once per frame in RenderGraph.execute().
        self.offscreen = None
        self.offscreen_started = False
        self.silhouette = None

        # Set by RenderGraph.execute() — reference to graph.resources.
        self.resources = None

    @property
    def no_drawings(self):
        return (len(self.opaque_drawings) == 0
                and len(self.transparent_drawings) == 0
                and len(self.highlight_drawings) == 0
                and len(self.on_top_drawings) == 0)


class RenderPass:
    """Base class for a single composable render pass."""

    name = None  # Subclasses must set this.

    def enabled(self, ctx):
        """Return whether this pass should execute."""
        return True

    def execute(self, ctx):
        """Perform the rendering work."""
        raise NotImplementedError


class RenderGraph:
    """Ordered list of render passes executed each frame."""

    def __init__(self):
        self._pre_view_passes = []
        self._per_view_passes = []
        self.resources = ResourcePool()

    # -- Construction --------------------------------------------------------

    def add_pre_view(self, p):
        self._pre_view_passes.append(p)

    def add_per_view(self, p):
        self._per_view_passes.append(p)

    def remove(self, name):
        self._pre_view_passes = [p for p in self._pre_view_passes
                                 if p.name != name]
        self._per_view_passes = [p for p in self._per_view_passes
                                 if p.name != name]

    def insert_after(self, after_name, p):
        for lst in (self._pre_view_passes, self._per_view_passes):
            for i, existing in enumerate(lst):
                if existing.name == after_name:
                    lst.insert(i + 1, p)
                    return
        raise KeyError(f'No pass named {after_name!r}')

    def insert_before(self, before_name, p):
        for lst in (self._pre_view_passes, self._per_view_passes):
            for i, existing in enumerate(lst):
                if existing.name == before_name:
                    lst.insert(i, p)
                    return
        raise KeyError(f'No pass named {before_name!r}')

    # -- Execution -----------------------------------------------------------

    def execute(self, ctx):
        """Run all passes for one frame."""
        ctx.resources = self.resources

        camera = ctx.camera
        r = ctx.renderer

        # A Vulkan submission's presentation mode is fixed at begin_frame.
        # Select every camera's first target before shadows can open it.
        # Cameras whose set_render_target also mutates per-view lighting
        # (CubeMapCamera) expose prepare_vulkan_target so shadow maps still
        # render with unrotated scene lights before view 0 begins.
        first_target_prepared = getattr(r, "backend_name", None) == "vulkan"
        prepared_target_only = False
        if first_target_prepared:
            prepare_target = getattr(camera, "prepare_vulkan_target", None)
            if prepare_target is not None:
                prepare_target(r)
                prepared_target_only = True
            else:
                camera.set_render_target(0, r)
            # Room-camera and other framebuffer textures must transition
            # before a render pass starts; a transition during texture bind
            # would end the pass in the middle of drawing the scene.
            textures = {}
            for drawings in (ctx.opaque_drawings, ctx.transparent_drawings,
                             ctx.highlight_drawings, ctx.on_top_drawings):
                for drawing in drawings:
                    texture = getattr(drawing, 'texture', None)
                    if getattr(texture, '_external', False):
                        textures[id(texture)] = texture
            for texture in textures.values():
                texture.prepare_for_sampling()

        # Resolve optional render targets after selecting cube face zero.
        # In particular, this prevents the high-precision scene target from
        # being mistaken for a screen target and nested around a cube face.
        self._resolve_subsystems(ctx)
        ctx.offscreen_started = False
        if first_target_prepared and ctx.offscreen is not None and not ctx.no_drawings:
            ctx.offscreen.start(r)
            ctx.offscreen_started = True

        # Pre-view passes (shadow maps).
        for p in self._pre_view_passes:
            if p.enabled(ctx):
                p.execute(ctx)

        # Per-view passes.
        for vnum in range(camera.number_of_views()):
            ctx.view_num = vnum
            if not (first_target_prepared and not prepared_target_only and vnum == 0):
                camera.set_render_target(vnum, r)

            if ctx.no_drawings:
                camera.draw_background(vnum, r)
                continue

            for p in self._per_view_passes:
                if p.enabled(ctx):
                    p.execute(ctx)

    @staticmethod
    def _resolve_subsystems(ctx):
        """Detect which optional subsystems are active this frame."""
        r = ctx.renderer

        offscreen = r.offscreen if r.offscreen.enabled else None
        if ctx.highlight_drawings and r.outline.offscreen_outline_needed:
            offscreen = r.offscreen
        if offscreen and r.current_framebuffer() is not r.default_framebuffer():
            offscreen = None
        ctx.offscreen = offscreen

        if getattr(r, "backend_name", "opengl") == "opengl":
            # OpenGL: the view's Silhouette object both holds the
            # parameters and implements the drawing.
            silhouette = ctx.view.silhouette
        else:
            # Metal/Vulkan: the renderer carries its own implementation
            # (driven by the view's Silhouette parameter object), or has
            # none and silhouettes are unavailable.
            silhouette = getattr(r, '_silhouette_impl', None)
            if silhouette is not None:
                silhouette.params = ctx.view.silhouette
        ctx.silhouette = silhouette

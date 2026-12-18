/*
 * Tuliq Image Annotator — offline edition.
 * Plain vanilla JS, no build step, no framework. Opens directly from disk
 * (double-click index.html) and never makes a network request.
 *
 * This file hand-ports the logic behind the web version at
 * https://www.tuliq.app/image-annotator (source: lib/annotations/*,
 * tools/image-annotator/*) so exported files stay byte-for-byte compatible
 * with that tool and with real YOLO/COCO/Pascal-VOC/VIA pipelines. There is
 * no session autosave here — export before closing the tab.
 */
(function () {
  "use strict";

  // ---------------------------------------------------------------------
  // 1. Constants
  // ---------------------------------------------------------------------

  var CLASS_COLOR_PALETTE = [
    "#3B6FE0", "#F5A623", "#16A34A", "#DC2626", "#7C3AED",
    "#0891B2", "#DB2777", "#65A30D", "#EA580C", "#4F46E5",
  ];

  var SHAPE_LABELS = {
    rect: "Rectangle",
    circle: "Circle",
    ellipse: "Ellipse",
    polygon: "Polygon",
    polyline: "Polyline",
    point: "Point",
  };

  var SHAPE_ORDER = ["rect", "circle", "ellipse", "polygon", "polyline", "point"];

  // Minimal inline icon glyphs (unicode) — no icon font/asset needed offline.
  var SHAPE_GLYPH = {
    rect: "▭",
    circle: "◯",
    ellipse: "⬭",
    polygon: "⬠",
    polyline: "〰",
    point: "•",
  };

  var FORMAT_LABELS = {
    yolo: "YOLO (.txt)",
    coco: "COCO (.json)",
    "pascal-voc": "Pascal VOC (.xml)",
    "via-csv": "VIA CSV (.csv)",
  };

  var MIN_SHAPE_SIZE = 3;

  // ---------------------------------------------------------------------
  // 2. Shape geometry — ported from lib/annotations/shapes.ts
  // ---------------------------------------------------------------------

  function getShapeBounds(shape) {
    switch (shape.type) {
      case "rect":
        return { x: shape.x, y: shape.y, width: shape.width, height: shape.height };
      case "circle":
        return { x: shape.cx - shape.r, y: shape.cy - shape.r, width: shape.r * 2, height: shape.r * 2 };
      case "ellipse":
        return { x: shape.cx - shape.rx, y: shape.cy - shape.ry, width: shape.rx * 2, height: shape.ry * 2 };
      case "point":
        return { x: shape.x, y: shape.y, width: 0, height: 0 };
      case "polygon":
      case "polyline": {
        if (shape.points.length === 0) return { x: 0, y: 0, width: 0, height: 0 };
        var xs = shape.points.map(function (p) { return p.x; });
        var ys = shape.points.map(function (p) { return p.y; });
        var minX = Math.min.apply(null, xs);
        var minY = Math.min.apply(null, ys);
        return { x: minX, y: minY, width: Math.max.apply(null, xs) - minX, height: Math.max.apply(null, ys) - minY };
      }
    }
  }

  function translateShape(shape, dx, dy) {
    switch (shape.type) {
      case "rect":
        return Object.assign({}, shape, { x: shape.x + dx, y: shape.y + dy });
      case "circle":
      case "ellipse":
        return Object.assign({}, shape, { cx: shape.cx + dx, cy: shape.cy + dy });
      case "point":
        return Object.assign({}, shape, { x: shape.x + dx, y: shape.y + dy });
      case "polygon":
      case "polyline":
        return Object.assign({}, shape, {
          points: shape.points.map(function (p) { return { x: p.x + dx, y: p.y + dy }; }),
        });
    }
  }

  function moveShape(shape, dx, dy, maxWidth, maxHeight) {
    var bounds = getShapeBounds(shape);
    var clampedDx = Math.max(-bounds.x, Math.min(dx, maxWidth - bounds.x - bounds.width));
    var clampedDy = Math.max(-bounds.y, Math.min(dy, maxHeight - bounds.y - bounds.height));
    return translateShape(shape, clampedDx, clampedDy);
  }

  function clampRectToBounds(rect, maxWidth, maxHeight) {
    var x = Math.max(0, Math.min(rect.x, maxWidth));
    var y = Math.max(0, Math.min(rect.y, maxHeight));
    return {
      x: x,
      y: y,
      width: Math.max(0, Math.min(rect.width, maxWidth - x)),
      height: Math.max(0, Math.min(rect.height, maxHeight - y)),
    };
  }

  function normalizeFlippedRect(x, y, width, height) {
    var nx = x, ny = y, nw = width, nh = height;
    if (nw < 0) { nx += nw; nw = -nw; }
    if (nh < 0) { ny += nh; nh = -nh; }
    return { x: nx, y: ny, width: nw, height: nh };
  }

  function clampShapeToBounds(shape, maxWidth, maxHeight) {
    switch (shape.type) {
      case "rect":
        return Object.assign({ type: "rect" }, clampRectToBounds(shape, maxWidth, maxHeight));
      case "circle": {
        var maxR = Math.max(1, Math.min(shape.cx, maxWidth - shape.cx, shape.cy, maxHeight - shape.cy));
        return Object.assign({}, shape, { r: Math.min(Math.max(1, shape.r), maxR) });
      }
      case "ellipse": {
        var maxRx = Math.max(1, Math.min(shape.cx, maxWidth - shape.cx));
        var maxRy = Math.max(1, Math.min(shape.cy, maxHeight - shape.cy));
        return Object.assign({}, shape, {
          rx: Math.min(Math.max(1, shape.rx), maxRx),
          ry: Math.min(Math.max(1, shape.ry), maxRy),
        });
      }
      case "point":
        return Object.assign({}, shape, {
          x: Math.max(0, Math.min(shape.x, maxWidth)),
          y: Math.max(0, Math.min(shape.y, maxHeight)),
        });
      case "polygon":
      case "polyline":
        return Object.assign({}, shape, {
          points: shape.points.map(function (p) {
            return { x: Math.max(0, Math.min(p.x, maxWidth)), y: Math.max(0, Math.min(p.y, maxHeight)) };
          }),
        });
    }
  }

  function resizeRect(original, handle, pointerX, pointerY, maxWidth, maxHeight) {
    var right = original.x + original.width;
    var bottom = original.y + original.height;
    var x = original.x, y = original.y, width = original.width, height = original.height;

    if (handle === "nw") {
      x = pointerX; y = pointerY; width = right - x; height = bottom - y;
    } else if (handle === "ne") {
      y = pointerY; width = pointerX - original.x; height = bottom - y;
    } else if (handle === "sw") {
      x = pointerX; width = right - x; height = pointerY - original.y;
    } else {
      width = pointerX - original.x; height = pointerY - original.y;
    }

    return clampRectToBounds(normalizeFlippedRect(x, y, width, height), maxWidth, maxHeight);
  }

  function resizeShape(original, handle, pointerX, pointerY, maxWidth, maxHeight) {
    if (original.type === "rect" && (handle === "nw" || handle === "ne" || handle === "sw" || handle === "se")) {
      return Object.assign({ type: "rect" }, resizeRect(original, handle, pointerX, pointerY, maxWidth, maxHeight));
    }
    if (original.type === "circle" && handle === "radius") {
      return clampShapeToBounds(
        Object.assign({}, original, { r: Math.hypot(pointerX - original.cx, pointerY - original.cy) }),
        maxWidth, maxHeight
      );
    }
    if (original.type === "ellipse" && handle === "rx") {
      return clampShapeToBounds(Object.assign({}, original, { rx: Math.abs(pointerX - original.cx) }), maxWidth, maxHeight);
    }
    if (original.type === "ellipse" && handle === "ry") {
      return clampShapeToBounds(Object.assign({}, original, { ry: Math.abs(pointerY - original.cy) }), maxWidth, maxHeight);
    }
    if ((original.type === "polygon" || original.type === "polyline") && handle.indexOf("vertex:") === 0) {
      var index = Number(handle.slice("vertex:".length));
      var points = original.points.map(function (p, i) {
        return i === index ? { x: pointerX, y: pointerY } : p;
      });
      return clampShapeToBounds(Object.assign({}, original, { points: points }), maxWidth, maxHeight);
    }
    return original;
  }

  function getHandles(shape) {
    switch (shape.type) {
      case "rect":
        return [
          { handle: "nw", x: shape.x, y: shape.y },
          { handle: "ne", x: shape.x + shape.width, y: shape.y },
          { handle: "sw", x: shape.x, y: shape.y + shape.height },
          { handle: "se", x: shape.x + shape.width, y: shape.y + shape.height },
        ];
      case "circle":
        return [{ handle: "radius", x: shape.cx + shape.r, y: shape.cy }];
      case "ellipse":
        return [
          { handle: "rx", x: shape.cx + shape.rx, y: shape.cy },
          { handle: "ry", x: shape.cx, y: shape.cy + shape.ry },
        ];
      case "polygon":
      case "polyline":
        return shape.points.map(function (p, i) { return { handle: "vertex:" + i, x: p.x, y: p.y }; });
      case "point":
        return [];
    }
  }

  function hitTestHandle(shape, px, py, radius) {
    var handles = getHandles(shape);
    for (var i = 0; i < handles.length; i++) {
      var h = handles[i];
      if (Math.abs(px - h.x) <= radius && Math.abs(py - h.y) <= radius) return h.handle;
    }
    return null;
  }

  function pointInPolygon(points, px, py) {
    var inside = false;
    for (var i = 0, j = points.length - 1; i < points.length; j = i++) {
      var xi = points[i].x, yi = points[i].y;
      var xj = points[j].x, yj = points[j].y;
      var intersect = (yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function distanceToSegment(px, py, x1, y1, x2, y2) {
    var dx = x2 - x1, dy = y2 - y1;
    var lenSq = dx * dx + dy * dy;
    var t = lenSq === 0 ? 0 : Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / lenSq));
    return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
  }

  function distanceToPolyline(points, px, py) {
    var min = Infinity;
    for (var i = 0; i < points.length - 1; i++) {
      min = Math.min(min, distanceToSegment(px, py, points[i].x, points[i].y, points[i + 1].x, points[i + 1].y));
    }
    return min;
  }

  function isPointInShape(shape, px, py, tolerance) {
    switch (shape.type) {
      case "rect":
        return px >= shape.x && px <= shape.x + shape.width && py >= shape.y && py <= shape.y + shape.height;
      case "circle":
        return Math.hypot(px - shape.cx, py - shape.cy) <= shape.r;
      case "ellipse": {
        var nx = (px - shape.cx) / shape.rx;
        var ny = (py - shape.cy) / shape.ry;
        return nx * nx + ny * ny <= 1;
      }
      case "point":
        return Math.hypot(px - shape.x, py - shape.y) <= tolerance;
      case "polygon":
        return pointInPolygon(shape.points, px, py);
      case "polyline":
        return distanceToPolyline(shape.points, px, py) <= tolerance;
    }
  }

  function hitTestShapes(regions, px, py, tolerance) {
    for (var i = regions.length - 1; i >= 0; i--) {
      if (isPointInShape(regions[i].shape, px, py, tolerance)) return regions[i].id;
    }
    return null;
  }

  function toBoundingBoxes(regions) {
    var skippedCount = 0;
    var boxes = regions
      .filter(function (r) {
        var keep = r.shape.type !== "point" && r.shape.type !== "polyline";
        if (!keep) skippedCount++;
        return keep;
      })
      .map(function (r) {
        return Object.assign({ className: r.className }, getShapeBounds(r.shape));
      });
    return { boxes: boxes, skippedCount: skippedCount };
  }

  // ---------------------------------------------------------------------
  // 3. Serializers — ported from lib/annotations/serializers/*
  // ---------------------------------------------------------------------

  function baseName(fileName) {
    return fileName.replace(/\.[^/.]+$/, "");
  }

  function serializeYolo(image, classNames) {
    return image.boxes
      .map(function (box) {
        var classIndex = classNames.indexOf(box.className);
        if (classIndex === -1) {
          throw new Error('Class "' + box.className + '" is not in the class list — cannot export as YOLO.');
        }
        var xCenter = (box.x + box.width / 2) / image.width;
        var yCenter = (box.y + box.height / 2) / image.height;
        var w = box.width / image.width;
        var h = box.height / image.height;
        return classIndex + " " + xCenter.toFixed(6) + " " + yCenter.toFixed(6) + " " + w.toFixed(6) + " " + h.toFixed(6);
      })
      .join("\n");
  }

  function serializeYoloClasses(classNames) {
    return classNames.join("\n");
  }

  function round2(n) {
    return Math.round(n * 100) / 100;
  }

  function serializeCoco(images, classNames) {
    classNames = classNames || [];
    var categoryIdByName = new Map();
    function registerCategory(name) {
      if (!categoryIdByName.has(name)) categoryIdByName.set(name, categoryIdByName.size + 1);
      return categoryIdByName.get(name);
    }
    classNames.forEach(registerCategory);

    var cocoImages = images.map(function (image, index) {
      return { id: index + 1, file_name: image.fileName, width: image.width, height: image.height };
    });

    var nextAnnotationId = 1;
    var annotations = [];
    images.forEach(function (image, imageIndex) {
      image.boxes.forEach(function (box) {
        annotations.push({
          id: nextAnnotationId++,
          image_id: imageIndex + 1,
          category_id: registerCategory(box.className),
          bbox: [round2(box.x), round2(box.y), round2(box.width), round2(box.height)],
          area: round2(box.width * box.height),
          iscrowd: 0,
        });
      });
    });

    var categories = [];
    categoryIdByName.forEach(function (id, name) {
      categories.push({ id: id, name: name, supercategory: "none" });
    });

    return JSON.stringify({ images: cocoImages, annotations: annotations, categories: categories }, null, 2);
  }

  function escapeXml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function serializePascalVoc(image) {
    var objects = image.boxes
      .map(function (box) {
        return (
          "  <object>\n" +
          "    <name>" + escapeXml(box.className) + "</name>\n" +
          "    <pose>Unspecified</pose>\n" +
          "    <truncated>0</truncated>\n" +
          "    <difficult>0</difficult>\n" +
          "    <bndbox>\n" +
          "      <xmin>" + Math.round(box.x) + "</xmin>\n" +
          "      <ymin>" + Math.round(box.y) + "</ymin>\n" +
          "      <xmax>" + Math.round(box.x + box.width) + "</xmax>\n" +
          "      <ymax>" + Math.round(box.y + box.height) + "</ymax>\n" +
          "    </bndbox>\n" +
          "  </object>"
        );
      })
      .join("\n");

    return (
      "<annotation>\n" +
      "  <filename>" + escapeXml(image.fileName) + "</filename>\n" +
      "  <size>\n" +
      "    <width>" + image.width + "</width>\n" +
      "    <height>" + image.height + "</height>\n" +
      "    <depth>3</depth>\n" +
      "  </size>\n" +
      objects + "\n" +
      "</annotation>"
    );
  }

  function csvEscape(field) {
    if (/[",\n]/.test(field)) return '"' + field.replace(/"/g, '""') + '"';
    return field;
  }

  function csvRow(fields) {
    return fields.map(csvEscape).join(",");
  }

  var VIA_HEADER = ["filename", "file_size", "file_attributes", "region_count", "region_id", "region_shape_attributes", "region_attributes"];

  function shapeAttributes(shape) {
    switch (shape.type) {
      case "rect":
        return { name: "rect", x: Math.round(shape.x), y: Math.round(shape.y), width: Math.round(shape.width), height: Math.round(shape.height) };
      case "circle":
        return { name: "circle", cx: Math.round(shape.cx), cy: Math.round(shape.cy), r: Math.round(shape.r) };
      case "ellipse":
        return { name: "ellipse", cx: Math.round(shape.cx), cy: Math.round(shape.cy), rx: Math.round(shape.rx), ry: Math.round(shape.ry) };
      case "polygon":
      case "polyline":
        return {
          name: shape.type,
          all_points_x: shape.points.map(function (p) { return Math.round(p.x); }),
          all_points_y: shape.points.map(function (p) { return Math.round(p.y); }),
        };
      case "point":
        return { name: "point", cx: Math.round(shape.x), cy: Math.round(shape.y) };
    }
  }

  function serializeViaCsv(images) {
    var rows = [];
    images.forEach(function (image) {
      if (image.regions.length === 0) {
        rows.push(csvRow([image.fileName, String(image.fileSize || 0), "{}", "0", "0", "{}", "{}"]));
        return;
      }
      image.regions.forEach(function (region, regionId) {
        var shape = JSON.stringify(shapeAttributes(region.shape));
        var attrs = JSON.stringify({ class: region.className });
        rows.push(csvRow([
          image.fileName,
          String(image.fileSize || 0),
          "{}",
          String(image.regions.length),
          String(regionId),
          shape,
          attrs,
        ]));
      });
    });
    return [csvRow(VIA_HEADER)].concat(rows).join("\n");
  }

  // buildExportFiles — ported from tools/image-annotator/logic.ts
  function buildExportFiles(images, classNames, format) {
    if (format === "via-csv") {
      return {
        files: [{
          fileName: "annotations.csv",
          content: serializeViaCsv(images.map(function (img) {
            return { fileName: img.fileName, regions: img.regions, fileSize: img.fileSize };
          })),
        }],
        skippedCount: 0,
      };
    }

    var skippedCount = 0;
    var bboxImages = images.map(function (img) {
      var result = toBoundingBoxes(img.regions);
      skippedCount += result.skippedCount;
      return { fileName: img.fileName, width: img.width, height: img.height, boxes: result.boxes };
    });

    if (format === "yolo") {
      var files = bboxImages.map(function (img) {
        return { fileName: baseName(img.fileName) + ".txt", content: serializeYolo(img, classNames) };
      });
      files.push({ fileName: "classes.txt", content: serializeYoloClasses(classNames) });
      return { files: files, skippedCount: skippedCount };
    }
    if (format === "pascal-voc") {
      return {
        files: bboxImages.map(function (img) {
          return { fileName: baseName(img.fileName) + ".xml", content: serializePascalVoc(img) };
        }),
        skippedCount: skippedCount,
      };
    }
    // coco
    return {
      files: [{ fileName: "annotations.json", content: serializeCoco(bboxImages, classNames) }],
      skippedCount: skippedCount,
    };
  }

  function validateNewClassName(existing, name) {
    var trimmed = name.trim();
    if (!trimmed) return "Class name can't be empty.";
    var lower = trimmed.toLowerCase();
    for (var i = 0; i < existing.length; i++) {
      if (existing[i].toLowerCase() === lower) return '"' + trimmed + '" is already in the class list.';
    }
    return null;
  }

  function isClassInUse(imagesBoxes, className) {
    return imagesBoxes.some(function (boxes) {
      return boxes.some(function (b) { return b.className === className; });
    });
  }

  function assignColorsByOrder(names) {
    var colors = new Map();
    names.forEach(function (name) {
      if (!colors.has(name)) colors.set(name, CLASS_COLOR_PALETTE[colors.size % CLASS_COLOR_PALETTE.length]);
    });
    return colors;
  }

  // ---------------------------------------------------------------------
  // 4. Download helper — ported from lib/download.ts
  // ---------------------------------------------------------------------

  function downloadBlob(fileName, blob) {
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = fileName;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  // ---------------------------------------------------------------------
  // 5. App state
  // ---------------------------------------------------------------------

  var state = {
    images: [], // { fileName, fileType, blob, url, imgEl, width, height, regions: [{id,className,shape}] }
    currentImageIndex: 0,
    classNames: [],
    activeClassIndex: null,
    activeShapeType: "rect",
    selectedRegionId: null,
    exportFormat: "yolo",
  };

  var nextRegionId = 0;
  var nextImageKey = 0;

  // Canvas interaction (mirrors AnnotatorCanvas.tsx's `interactionRef`/draft state)
  var interaction = null; // {mode:"dragging"|"moving"|"resizing", ...}
  var draftShape = null;
  var drawingPoints = null; // click-to-add-vertex polygon/polyline in progress
  var cursorPos = null;

  function currentImage() {
    return state.images[state.currentImageIndex];
  }

  function colorMap() {
    var names = state.classNames.length > 0
      ? state.classNames
      : state.images.reduce(function (acc, img) {
          img.regions.forEach(function (r) { acc.push(r.className); });
          return acc;
        }, []);
    return assignColorsByOrder(names);
  }

  // ---------------------------------------------------------------------
  // 6. DOM references
  // ---------------------------------------------------------------------

  var el = {
    fileInput: document.getElementById("file-input"),
    folderInput: document.getElementById("folder-input"),
    loadError: document.getElementById("load-error"),
    thumbList: document.getElementById("thumb-list"),
    shapeToolbar: document.getElementById("shape-toolbar"),
    shapeHint: document.getElementById("shape-hint"),
    canvas: document.getElementById("canvas"),
    canvasEmpty: document.getElementById("canvas-empty"),
    canvasWrap: document.getElementById("canvas-wrap"),
    imageMeta: document.getElementById("image-meta"),
    noClassHint: document.getElementById("no-class-hint"),
    classList: document.getElementById("class-list"),
    classInput: document.getElementById("class-input"),
    addClassBtn: document.getElementById("add-class-btn"),
    classError: document.getElementById("class-error"),
    regionList: document.getElementById("region-list"),
    exportFormat: document.getElementById("export-format"),
    exportBtn: document.getElementById("export-btn"),
    exportCount: document.getElementById("export-count"),
    exportNote: document.getElementById("export-note"),
    formatNote: document.getElementById("format-note"),
  };

  var ctx = el.canvas.getContext("2d");

  // ---------------------------------------------------------------------
  // 7. Rendering
  // ---------------------------------------------------------------------

  function describeShape(shape) {
    switch (shape.type) {
      case "rect": return Math.round(shape.width) + "×" + Math.round(shape.height);
      case "circle": return "r=" + Math.round(shape.r);
      case "ellipse": return "rx=" + Math.round(shape.rx) + " ry=" + Math.round(shape.ry);
      case "polygon":
      case "polyline": return shape.points.length + " pts";
      case "point": return "(" + Math.round(shape.x) + ", " + Math.round(shape.y) + ")";
    }
  }

  function renderThumbnails() {
    el.thumbList.innerHTML = "";
    if (state.images.length === 0) {
      var empty = document.createElement("p");
      empty.className = "muted small";
      empty.textContent = "No images yet.";
      el.thumbList.appendChild(empty);
      return;
    }
    state.images.forEach(function (img, i) {
      var item = document.createElement("button");
      item.type = "button";
      item.className = "thumb" + (i === state.currentImageIndex ? " thumb--active" : "");
      item.innerHTML =
        '<img src="' + img.url + '" alt="" />' +
        '<span class="thumb-bar"><span class="thumb-name"></span><span>' + img.regions.length + "</span></span>" +
        '<span class="thumb-remove" title="Remove">×</span>';
      item.querySelector(".thumb-name").textContent = img.fileName;
      item.addEventListener("click", function () {
        state.currentImageIndex = i;
        state.selectedRegionId = null;
        renderAll();
      });
      item.querySelector(".thumb-remove").addEventListener("click", function (e) {
        e.stopPropagation();
        removeImage(i);
      });
      el.thumbList.appendChild(item);
    });
  }

  function renderShapeToolbar() {
    el.shapeToolbar.innerHTML = "";
    SHAPE_ORDER.forEach(function (type) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.title = SHAPE_LABELS[type];
      btn.className = "shape-btn" + (state.activeShapeType === type ? " shape-btn--active" : "");
      btn.textContent = SHAPE_GLYPH[type];
      btn.addEventListener("click", function () {
        state.activeShapeType = type;
        cancelMultipointShape();
        renderAll();
      });
      el.shapeToolbar.appendChild(btn);
    });
    el.shapeHint.textContent =
      state.activeShapeType === "polygon" || state.activeShapeType === "polyline"
        ? "Click to add points, double-click or Enter to finish, Esc to cancel"
        : state.activeShapeType === "point"
        ? "Click to place"
        : "Click-drag to draw";
  }

  function renderClassList() {
    el.classList.innerHTML = "";
    var cmap = colorMap();
    state.classNames.forEach(function (name, i) {
      var row = document.createElement("div");
      row.className = "class-row" + (i === state.activeClassIndex ? " class-row--active" : "");
      row.innerHTML =
        '<span class="swatch"></span>' +
        (i < 9 ? '<span class="key-badge">' + (i + 1) + "</span>" : "") +
        '<span class="class-name"></span>' +
        '<button type="button" class="remove-btn" title="Remove">×</button>';
      row.querySelector(".swatch").style.backgroundColor = cmap.get(name);
      row.querySelector(".class-name").textContent = name;
      row.addEventListener("click", function () {
        state.activeClassIndex = i;
        renderAll();
      });
      row.querySelector(".remove-btn").addEventListener("click", function (e) {
        e.stopPropagation();
        removeClass(i);
      });
      el.classList.appendChild(row);
    });
  }

  function renderRegionList() {
    el.regionList.innerHTML = "";
    var img = currentImage();
    var regions = img ? img.regions : [];
    if (regions.length === 0) {
      var empty = document.createElement("p");
      empty.className = "muted small";
      empty.textContent = "No boxes on this image yet.";
      el.regionList.appendChild(empty);
      return;
    }
    var cmap = colorMap();
    regions.forEach(function (region) {
      var row = document.createElement("div");
      row.className = "region-row" + (region.id === state.selectedRegionId ? " region-row--active" : "");
      row.innerHTML =
        '<span class="swatch"></span>' +
        '<span class="glyph"></span>' +
        '<span class="region-name"></span>' +
        '<span class="muted region-dims"></span>' +
        '<button type="button" class="remove-btn" title="Remove">×</button>';
      row.querySelector(".swatch").style.backgroundColor = cmap.get(region.className);
      row.querySelector(".glyph").textContent = SHAPE_GLYPH[region.shape.type];
      row.querySelector(".region-name").textContent = region.className;
      row.querySelector(".region-dims").textContent = describeShape(region.shape);
      row.addEventListener("click", function () {
        state.selectedRegionId = region.id;
        renderAll();
      });
      row.querySelector(".remove-btn").addEventListener("click", function (e) {
        e.stopPropagation();
        deleteRegion(region.id);
      });
      el.regionList.appendChild(row);
    });
  }

  function renderExportPanel() {
    var total = state.images.reduce(function (sum, img) { return sum + img.regions.length; }, 0);
    el.exportCount.textContent = "(" + total + " box" + (total === 1 ? "" : "es") + " total)";
    el.exportBtn.disabled = state.images.length === 0;
    el.formatNote.style.display = state.exportFormat !== "via-csv" ? "" : "none";
  }

  function redrawCanvas() {
    var img = currentImage();
    if (!img) {
      el.canvas.style.display = "none";
      el.canvasEmpty.style.display = "";
      el.imageMeta.textContent = "";
      return;
    }
    el.canvas.style.display = "";
    el.canvasEmpty.style.display = "none";
    el.imageMeta.textContent = (state.currentImageIndex + 1) + " / " + state.images.length + " · " + img.width + "×" + img.height;

    el.canvas.width = img.width;
    el.canvas.height = img.height;
    ctx.clearRect(0, 0, img.width, img.height);
    ctx.drawImage(img.imgEl, 0, 0, img.width, img.height);

    var lineWidth = Math.max(2, Math.round(img.width / 400));
    var fontSize = Math.max(14, Math.round(img.width / 60));
    var handleRadius = Math.max(5, Math.round(img.width / 200));
    var cmap = colorMap();
    var activeClassName = state.activeClassIndex !== null ? state.classNames[state.activeClassIndex] : null;

    function strokeShape(shape) {
      ctx.beginPath();
      if (shape.type === "rect") {
        ctx.rect(shape.x, shape.y, shape.width, shape.height);
      } else if (shape.type === "circle") {
        ctx.arc(shape.cx, shape.cy, shape.r, 0, Math.PI * 2);
      } else if (shape.type === "ellipse") {
        ctx.ellipse(shape.cx, shape.cy, shape.rx, shape.ry, 0, 0, Math.PI * 2);
      } else if (shape.type === "polygon") {
        shape.points.forEach(function (p, i) { i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y); });
        ctx.closePath();
      } else if (shape.type === "polyline") {
        shape.points.forEach(function (p, i) { i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y); });
      } else {
        ctx.arc(shape.x, shape.y, Math.max(3, lineWidth), 0, Math.PI * 2);
      }
      ctx.stroke();
      if (shape.type === "point") ctx.fill();
    }

    (img.regions || []).forEach(function (region) {
      var color = cmap.get(region.className) || "#3B6FE0";
      var isSelected = region.id === state.selectedRegionId;
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = isSelected ? lineWidth * 1.5 : lineWidth;
      strokeShape(region.shape);

      var bounds = getShapeBounds(region.shape);
      ctx.font = fontSize + "px sans-serif";
      var textWidth = ctx.measureText(region.className).width;
      var labelHeight = fontSize + 8;
      var labelY = Math.max(0, bounds.y - labelHeight);
      ctx.fillStyle = color;
      ctx.fillRect(bounds.x, labelY, textWidth + 12, labelHeight);
      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(region.className, bounds.x + 6, labelY + fontSize);

      if (isSelected) {
        ctx.fillStyle = "#FFFFFF";
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        getHandles(region.shape).forEach(function (h) {
          ctx.beginPath();
          ctx.arc(h.x, h.y, handleRadius, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        });
      }
    });

    if (draftShape) {
      ctx.strokeStyle = (activeClassName && cmap.get(activeClassName)) || "#3B6FE0";
      ctx.lineWidth = lineWidth;
      ctx.setLineDash([6, 4]);
      strokeShape(draftShape);
      ctx.setLineDash([]);
    }

    if (drawingPoints && drawingPoints.length > 0) {
      var color2 = (activeClassName && cmap.get(activeClassName)) || "#3B6FE0";
      ctx.strokeStyle = color2;
      ctx.fillStyle = color2;
      ctx.lineWidth = lineWidth;
      ctx.beginPath();
      drawingPoints.forEach(function (p, i) { i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y); });
      if (cursorPos) {
        ctx.setLineDash([6, 4]);
        ctx.lineTo(cursorPos.x, cursorPos.y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      drawingPoints.forEach(function (p) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, handleRadius * 0.6, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    el.canvas.style.cursor = activeClassName ? "crosshair" : "default";
    el.noClassHint.style.display = activeClassName ? "none" : "";
  }

  function renderAll() {
    renderThumbnails();
    renderShapeToolbar();
    renderClassList();
    renderRegionList();
    renderExportPanel();
    redrawCanvas();
  }

  // ---------------------------------------------------------------------
  // 8. Image loading
  // ---------------------------------------------------------------------

  function loadImageFromBlob(blob, fileName, fileType) {
    return new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(blob);
      var img = new Image();
      img.onload = function () {
        resolve({
          key: nextImageKey++,
          fileName: fileName,
          fileType: fileType,
          blob: blob,
          url: url,
          imgEl: img,
          width: img.naturalWidth,
          height: img.naturalHeight,
          regions: [],
        });
      };
      img.onerror = function () { reject(new Error('Could not load "' + fileName + '" as an image.')); };
      img.src = url;
    });
  }

  function handleFilesSelected(fileList) {
    var files = Array.prototype.filter.call(fileList, function (f) {
      return f.type.indexOf("image/") === 0 || /\.(png|jpe?g|gif|webp|bmp|svg)$/i.test(f.name);
    });
    if (files.length === 0) {
      el.loadError.textContent = "No image files were found in that selection.";
      return;
    }
    Promise.all(files.map(function (f) { return loadImageFromBlob(f, f.name, f.type); }))
      .then(function (loaded) {
        state.images = state.images.concat(loaded);
        el.loadError.textContent = "";
        renderAll();
      })
      .catch(function (err) {
        el.loadError.textContent = err.message || "Could not load one of the selected images.";
      });
  }

  function removeImage(index) {
    URL.revokeObjectURL(state.images[index].url);
    state.images.splice(index, 1);
    if (state.currentImageIndex >= state.images.length) {
      state.currentImageIndex = Math.max(0, state.images.length - 1);
    }
    state.selectedRegionId = null;
    renderAll();
  }

  // ---------------------------------------------------------------------
  // 9. Classes
  // ---------------------------------------------------------------------

  function addClass() {
    var error = validateNewClassName(state.classNames, el.classInput.value);
    if (error) {
      el.classError.textContent = error;
      return;
    }
    state.classNames.push(el.classInput.value.trim());
    el.classInput.value = "";
    el.classError.textContent = "";
    if (state.activeClassIndex === null) state.activeClassIndex = 0;
    renderAll();
  }

  function removeClass(index) {
    var name = state.classNames[index];
    if (isClassInUse(state.images.map(function (img) { return img.regions; }), name)) {
      el.classError.textContent = 'Can\'t remove "' + name + '" — it\'s still used by one or more boxes.';
      return;
    }
    state.classNames.splice(index, 1);
    if (state.activeClassIndex !== null) {
      if (state.activeClassIndex === index) {
        state.activeClassIndex = state.classNames.length > 0 ? 0 : null;
      } else if (state.activeClassIndex > index) {
        state.activeClassIndex -= 1;
      }
    }
    el.classError.textContent = "";
    renderAll();
  }

  // ---------------------------------------------------------------------
  // 10. Regions
  // ---------------------------------------------------------------------

  function updateCurrentImageRegions(updater) {
    var img = currentImage();
    if (!img) return;
    img.regions = updater(img.regions);
  }

  function addShape(shape) {
    if (state.activeClassIndex === null) return;
    var region = { id: "region-" + nextRegionId++, className: state.classNames[state.activeClassIndex], shape: shape };
    updateCurrentImageRegions(function (regions) { return regions.concat([region]); });
    state.selectedRegionId = region.id;
    renderAll();
  }

  function updateShape(id, shape) {
    updateCurrentImageRegions(function (regions) {
      return regions.map(function (r) { return r.id === id ? Object.assign({}, r, { shape: shape }) : r; });
    });
    redrawCanvas();
    renderRegionList();
    renderExportPanel();
  }

  function deleteRegion(id) {
    updateCurrentImageRegions(function (regions) { return regions.filter(function (r) { return r.id !== id; }); });
    if (state.selectedRegionId === id) state.selectedRegionId = null;
    renderAll();
  }

  // ---------------------------------------------------------------------
  // 11. Canvas interaction — ported from AnnotatorCanvas.tsx
  // ---------------------------------------------------------------------

  function createDragShape(shapeType, startX, startY, x, y) {
    if (shapeType === "rect") {
      return { type: "rect", x: Math.min(startX, x), y: Math.min(startY, y), width: Math.abs(x - startX), height: Math.abs(y - startY) };
    }
    if (shapeType === "circle") {
      return { type: "circle", cx: startX, cy: startY, r: Math.hypot(x - startX, y - startY) };
    }
    return { type: "ellipse", cx: startX, cy: startY, rx: Math.abs(x - startX), ry: Math.abs(y - startY) };
  }

  function toCanvasCoords(e) {
    var rect = el.canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) * el.canvas.width) / rect.width,
      y: ((e.clientY - rect.top) * el.canvas.height) / rect.height,
    };
  }

  function finishMultipointShape() {
    if (!drawingPoints) return;
    var minPoints = state.activeShapeType === "polyline" ? 2 : 3;
    if (drawingPoints.length >= minPoints) {
      addShape({ type: state.activeShapeType, points: drawingPoints });
    }
    drawingPoints = null;
    cursorPos = null;
    redrawCanvas();
  }

  function cancelMultipointShape() {
    drawingPoints = null;
    cursorPos = null;
  }

  function finishDragInteraction() {
    if (interaction && interaction.mode === "dragging" && draftShape) {
      var bounds = getShapeBounds(draftShape);
      if (bounds.width >= MIN_SHAPE_SIZE && bounds.height >= MIN_SHAPE_SIZE) {
        addShape(draftShape);
      }
      draftShape = null;
    }
    interaction = null;
    redrawCanvas();
  }

  function activeClassName() {
    return state.activeClassIndex !== null ? state.classNames[state.activeClassIndex] : null;
  }

  el.canvas.addEventListener("mousedown", function (e) {
    var img = currentImage();
    if (!img) return;
    var p = toCanvasCoords(e);

    if (drawingPoints !== null) {
      drawingPoints = drawingPoints.concat([p]);
      redrawCanvas();
      return;
    }

    var handleRadius = Math.max(5, Math.round(img.width / 200));
    var selectTolerance = Math.max(6, Math.round(img.width / 150));

    var selectedRegion = img.regions.filter(function (r) { return r.id === state.selectedRegionId; })[0];
    if (selectedRegion) {
      var handle = hitTestHandle(selectedRegion.shape, p.x, p.y, handleRadius);
      if (handle) {
        interaction = { mode: "resizing", regionId: selectedRegion.id, handle: handle, original: selectedRegion.shape };
        return;
      }
    }

    var hitId = hitTestShapes(img.regions, p.x, p.y, selectTolerance);
    if (hitId) {
      state.selectedRegionId = hitId;
      var region = img.regions.filter(function (r) { return r.id === hitId; })[0];
      interaction = { mode: "moving", regionId: hitId, original: region.shape, startX: p.x, startY: p.y };
      renderRegionList();
      redrawCanvas();
      return;
    }

    if (!activeClassName()) return;
    state.selectedRegionId = null;

    if (state.activeShapeType === "point") {
      addShape({ type: "point", x: p.x, y: p.y });
      return;
    }
    if (state.activeShapeType === "polygon" || state.activeShapeType === "polyline") {
      drawingPoints = [p];
      redrawCanvas();
      return;
    }
    interaction = { mode: "dragging", shapeType: state.activeShapeType, startX: p.x, startY: p.y };
    draftShape = createDragShape(state.activeShapeType, p.x, p.y, p.x, p.y);
    redrawCanvas();
  });

  el.canvas.addEventListener("mousemove", function (e) {
    var img = currentImage();
    if (!img) return;
    var p = toCanvasCoords(e);

    if (drawingPoints !== null) {
      cursorPos = p;
      redrawCanvas();
      return;
    }

    if (!interaction) return;

    if (interaction.mode === "dragging") {
      draftShape = createDragShape(interaction.shapeType, interaction.startX, interaction.startY, p.x, p.y);
      redrawCanvas();
      return;
    }
    if (interaction.mode === "moving") {
      var dx = p.x - interaction.startX;
      var dy = p.y - interaction.startY;
      updateShape(interaction.regionId, moveShape(interaction.original, dx, dy, img.width, img.height));
      return;
    }
    updateShape(interaction.regionId, resizeShape(interaction.original, interaction.handle, p.x, p.y, img.width, img.height));
  });

  el.canvas.addEventListener("mouseup", finishDragInteraction);
  el.canvas.addEventListener("mouseleave", finishDragInteraction);
  el.canvas.addEventListener("dblclick", finishMultipointShape);

  // ---------------------------------------------------------------------
  // 12. Keyboard shortcuts — ported from ImageAnnotatorClient.tsx
  // ---------------------------------------------------------------------

  window.addEventListener("keydown", function (e) {
    var tag = (e.target && e.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

    if (e.key === "Escape") {
      cancelMultipointShape();
      redrawCanvas();
    } else if (e.key === "Enter") {
      finishMultipointShape();
    } else if (e.key >= "1" && e.key <= "9") {
      var idx = Number(e.key) - 1;
      if (idx < state.classNames.length) {
        state.activeClassIndex = idx;
        renderAll();
      }
    } else if (e.key === "ArrowLeft") {
      state.currentImageIndex = Math.max(0, state.currentImageIndex - 1);
      state.selectedRegionId = null;
      renderAll();
    } else if (e.key === "ArrowRight") {
      state.currentImageIndex = Math.min(state.images.length - 1, state.currentImageIndex + 1);
      state.selectedRegionId = null;
      renderAll();
    } else if ((e.key === "Delete" || e.key === "Backspace") && state.selectedRegionId) {
      e.preventDefault();
      deleteRegion(state.selectedRegionId);
    }
  });

  // ---------------------------------------------------------------------
  // 13. Export
  // ---------------------------------------------------------------------

  function handleExport() {
    var exportImages = state.images.map(function (img) {
      return {
        fileName: img.fileName,
        width: img.width,
        height: img.height,
        fileSize: img.blob.size,
        regions: img.regions.map(function (r) { return { className: r.className, shape: r.shape }; }),
      };
    });
    var result = buildExportFiles(exportImages, state.classNames, state.exportFormat);

    el.exportNote.textContent = result.skippedCount > 0
      ? result.skippedCount + " point/polyline box" + (result.skippedCount === 1 ? "" : "es") + " skipped — " + FORMAT_LABELS[state.exportFormat] + " only supports bounding boxes."
      : "";

    if (result.files.length === 1) {
      downloadBlob(result.files[0].fileName, new Blob([result.files[0].content], { type: "text/plain" }));
      return;
    }

    var zip = new JSZip();
    result.files.forEach(function (f) { zip.file(f.fileName, f.content); });
    zip.generateAsync({ type: "blob" }).then(function (blob) {
      downloadBlob("annotations_" + state.exportFormat + ".zip", blob);
    });
  }

  // ---------------------------------------------------------------------
  // 14. Wire up static controls
  // ---------------------------------------------------------------------

  el.fileInput.addEventListener("change", function (e) {
    handleFilesSelected(e.target.files);
    e.target.value = "";
  });
  el.folderInput.addEventListener("change", function (e) {
    handleFilesSelected(e.target.files);
    e.target.value = "";
  });
  el.addClassBtn.addEventListener("click", addClass);
  el.classInput.addEventListener("keydown", function (e) {
    if (e.key === "Enter") addClass();
  });
  el.exportFormat.addEventListener("change", function () {
    state.exportFormat = el.exportFormat.value;
    el.exportNote.textContent = "";
    renderExportPanel();
  });
  el.exportBtn.addEventListener("click", handleExport);

  // Revoke every object URL on unload — not strictly required (the tab is
  // closing anyway) but keeps behavior parity with the web version.
  window.addEventListener("beforeunload", function () {
    state.images.forEach(function (img) { URL.revokeObjectURL(img.url); });
  });

  renderAll();
})();

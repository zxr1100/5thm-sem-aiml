/**
 * GPAR Interactive Network Topology Designer & Live Visualizer.
 * Supports:
 * - Drag-and-drop node repositioning
 * - Click-to-create nodes on empty canvas (auto-ID)
 * - Click-and-drag (or two-click) edge creation (directed & undirected)
 * - Node & link selection with visual highlights
 * - Route path highlighting, predicted congestion badges, and animated packets
 */

class NetworkVisualizer {
  constructor(canvasId, tooltipId, options = {}) {
    this.canvas = document.getElementById(canvasId);
    if (!this.canvas) return;
    this.ctx = this.canvas.getContext('2d');
    this.tooltip = tooltipId ? document.getElementById(tooltipId) : null;
    this.options = {
      instanceId: options.instanceId || canvasId,
      emitWindowEvents: options.emitWindowEvents !== undefined ? options.emitWindowEvents : true,
      onSelect: options.onSelect || null,
      onAddNode: options.onAddNode || null,
      onAddLink: options.onAddLink || null,
      onNodeMoved: options.onNodeMoved || null,
      readOnly: !!options.readOnly,
    };

    this.WORLD_W = 980;
    this.WORLD_H = 560;
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;

    this.rawTopology = null;
    this.nodes = [];
    this.links = [];
    this.flows = [];

    // Selection & Interaction state
    this.mode = 'select'; // 'select' | 'add_node' | 'add_edge'
    this.connectDirected = false;
    this.hoveredObject = null;
    this.selectedNode = null;
    this.selectedLink = null;
    this.highlightedPath = []; // e.g. ['N0', 'N1', 'N5']
    this.previousPath = [];    // previous path before GPAR reroute

    // Dragging / Connecting state
    this.draggingNode = null;
    this.dragMoved = false;
    this.dragOffsetX = 0;
    this.dragOffsetY = 0;
    this.connectSourceNode = null;
    this.pointerX = 0;
    this.pointerY = 0;

    // Animated representative traffic units (only active after Play/Step)
    this.packets = [];
    this.animationEnabled = false;
    this.frameCount = 0;
    this.animationFrameId = null;

    this.initCanvasSize();
    this.attachEvents();
    this.startAnimationLoop();
  }

  setAnimationActive(enabled, clearExisting = false) {
    this.animationEnabled = !!enabled;
    if (clearExisting) {
      this.packets = [];
    }
  }

  setViewport(zoom = 1.0, panX = 0, panY = 0) {
    this.zoom = Math.max(0.6, Math.min(2.2, zoom));
    this.panX = panX;
    this.panY = panY;
    this.nodes.forEach(n => {
      const pt = this.toScreen(n.x, n.y);
      n.screenX = pt.x;
      n.screenY = pt.y;
    });
  }

  setPreviousPath(pathNodes) {
    this.previousPath = Array.isArray(pathNodes) ? pathNodes : [];
  }

  setMode(newMode) {
    this.mode = newMode;
    this.connectSourceNode = null;
    this.draggingNode = null;
    if (newMode === 'add_node') {
      this.canvas.style.cursor = 'copy';
    } else if (newMode === 'add_edge') {
      this.canvas.style.cursor = 'crosshair';
    } else {
      this.canvas.style.cursor = 'default';
    }
  }

  setDirectedMode(isDirected) {
    this.connectDirected = !!isDirected;
  }

  setHighlightedPath(pathNodes) {
    this.highlightedPath = Array.isArray(pathNodes) ? pathNodes : [];
  }

  initCanvasSize() {
    if (!this.canvas || !this.canvas.parentElement) return;
    const rect = this.canvas.parentElement.getBoundingClientRect();
    this.canvas.width = Math.max(280, rect.width || 800);
    const parentH = rect.height || 540;
    this.canvas.height = parentH >= 380 ? 540 : Math.max(240, parentH);
    this.nodeRadius = this.canvas.height < 360 ? 15 : 20;
    if (this.nodes.length > 0) {
      this.nodes.forEach(n => {
        const pt = this.toScreen(n.x, n.y);
        n.screenX = pt.x;
        n.screenY = pt.y;
        n.radius = this.nodeRadius;
      });
    }
  }

  toScreen(wx, wy) {
    const cx = this.canvas.width / 2;
    const cy = this.canvas.height / 2;
    const sx = (wx / this.WORLD_W) * this.canvas.width;
    const sy = (wy / this.WORLD_H) * this.canvas.height;
    return {
      x: cx + (sx - cx) * this.zoom + this.panX,
      y: cy + (sy - cy) * this.zoom + this.panY
    };
  }

  toWorld(sx, sy) {
    const cx = this.canvas.width / 2;
    const cy = this.canvas.height / 2;
    const ux = cx + (sx - this.panX - cx) / this.zoom;
    const uy = cy + (sy - this.panY - cy) / this.zoom;
    return {
      x: Math.round(Math.max(30, Math.min(this.WORLD_W - 30, (ux / this.canvas.width) * this.WORLD_W))),
      y: Math.round(Math.max(30, Math.min(this.WORLD_H - 30, (uy / this.canvas.height) * this.WORLD_H)))
    };
  }

  _getCanvasCoords(e) {
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: (e.clientX - rect.left) * (this.canvas.width / rect.width),
      y: (e.clientY - rect.top) * (this.canvas.height / rect.height),
      relX: e.clientX - rect.left,
      relY: e.clientY - rect.top
    };
  }

  attachEvents() {
    window.addEventListener('resize', () => this.initCanvasSize());

    this.canvas.addEventListener('mousedown', (e) => {
      const { x, y } = this._getCanvasCoords(e);
      this.pointerX = x;
      this.pointerY = y;
      this.handleMouseDown(x, y, e);
    });

    this.canvas.addEventListener('mousemove', (e) => {
      const { x, y, relX, relY } = this._getCanvasCoords(e);
      this.pointerX = x;
      this.pointerY = y;
      this.handleMouseMove(x, y, relX, relY);
    });

    window.addEventListener('mouseup', (e) => {
      if (!this.draggingNode && !(this.mode === 'add_edge' && this.connectSourceNode)) return;
      const { x, y } = this._getCanvasCoords(e);
      this.handleMouseUp(x, y);
    });

    this.canvas.addEventListener('dblclick', (e) => {
      if (this.options.readOnly) return;
      const { x, y } = this._getCanvasCoords(e);
      const hitNode = this.findNodeAt(x, y);
      const hitLink = this.findLinkAt(x, y);
      if (!hitNode && !hitLink) {
        const worldPt = this.toWorld(x, y);
        if (this.options.onAddNode) this.options.onAddNode(worldPt);
        if (this.options.emitWindowEvents) {
          window.dispatchEvent(new CustomEvent('canvas-add-node', { detail: worldPt }));
        }
      }
    });

    this.canvas.addEventListener('mouseleave', () => {
      this.hoveredObject = null;
      if (this.tooltip) this.tooltip.style.display = 'none';
    });
  }

  findNodeAt(x, y) {
    return this.nodes.find(n => {
      const dx = n.screenX - x;
      const dy = n.screenY - y;
      return Math.sqrt(dx * dx + dy * dy) <= n.radius + 5;
    }) || null;
  }

  findLinkAt(x, y) {
    return this.links.find(l => {
      const uNode = this.nodes.find(n => n.id === (l.source || l.u));
      const vNode = this.nodes.find(n => n.id === (l.target || l.v));
      if (!uNode || !vNode) return false;
      return this.distanceToSegment(x, y, uNode.screenX, uNode.screenY, vNode.screenX, vNode.screenY) < 10;
    }) || null;
  }

  handleMouseDown(x, y, e) {
    const clickedNode = this.findNodeAt(x, y);
    const clickedLink = clickedNode ? null : this.findLinkAt(x, y);

    if (this.mode === 'add_node' && !this.options.readOnly) {
      if (!clickedNode) {
        const worldPt = this.toWorld(x, y);
        if (this.options.onAddNode) this.options.onAddNode(worldPt);
        if (this.options.emitWindowEvents) {
          window.dispatchEvent(new CustomEvent('canvas-add-node', { detail: worldPt }));
        }
      } else {
        this.selectNode(clickedNode);
      }
      return;
    }

    if ((this.mode === 'add_edge' || (this.mode === 'select' && e.shiftKey && clickedNode)) && !this.options.readOnly) {
      if (clickedNode) {
        if (this.connectSourceNode && this.connectSourceNode.id !== clickedNode.id) {
          // Complete two-click connection
          const src = this.connectSourceNode.id;
          const dst = clickedNode.id;
          this.connectSourceNode = null;
          if (this.options.onAddLink) this.options.onAddLink(src, dst, this.connectDirected);
          if (this.options.emitWindowEvents) {
            window.dispatchEvent(new CustomEvent('canvas-add-link', {
              detail: { source: src, target: dst, directed: this.connectDirected }
            }));
          }
        } else {
          this.connectSourceNode = clickedNode;
          this.selectNode(clickedNode);
        }
      } else {
        this.connectSourceNode = null;
      }
      return;
    }

    // Default 'select' mode
    if (clickedNode) {
      this.draggingNode = clickedNode;
      this.dragMoved = false;
      this.dragOffsetX = x - clickedNode.screenX;
      this.dragOffsetY = y - clickedNode.screenY;
      this.selectNode(clickedNode);
    } else if (clickedLink) {
      this.selectLink(clickedLink);
    } else {
      this.clearSelection();
    }
  }

  handleMouseMove(x, y, relX, relY) {
    // Active node dragging
    if (this.draggingNode) {
      const nx = Math.max(25, Math.min(this.canvas.width - 25, x - this.dragOffsetX));
      const ny = Math.max(25, Math.min(this.canvas.height - 25, y - this.dragOffsetY));
      if (Math.abs(nx - this.draggingNode.screenX) > 2 || Math.abs(ny - this.draggingNode.screenY) > 2) {
        this.dragMoved = true;
      }
      this.draggingNode.screenX = nx;
      this.draggingNode.screenY = ny;
      const worldPt = this.toWorld(nx, ny);
      this.draggingNode.x = worldPt.x;
      this.draggingNode.y = worldPt.y;
      if (this.tooltip) this.tooltip.style.display = 'none';
      return;
    }

    // Active edge drag preview
    if (this.connectSourceNode) {
      this.hoveredObject = this.findNodeAt(x, y);
      if (this.tooltip) this.tooltip.style.display = 'none';
      return;
    }

    // Hover tooltips
    const hoveredNode = this.findNodeAt(x, y);
    if (hoveredNode) {
      this.hoveredObject = hoveredNode;
      this.canvas.style.cursor = this.mode === 'select' ? 'grab' : 'crosshair';
      const roleLabel = hoveredNode.role && hoveredNode.role !== 'normal'
        ? `<br>Role: <strong class="text-warning">${hoveredNode.role.toUpperCase()}</strong>`
        : '';
      this.showTooltip(relX, relY, `
        <strong>Router ${hoveredNode.id}</strong><br>
        <span class="text-muted">${hoveredNode.name}</span><br>
        Degree: ${hoveredNode.degree || 0} links${roleLabel}
      `);
      return;
    }

    const hoveredLink = this.findLinkAt(x, y);
    if (hoveredLink) {
      this.hoveredObject = hoveredLink;
      this.canvas.style.cursor = 'pointer';
      const uPct = Math.round((hoveredLink.utilization || 0) * 100);
      const uHatPct = Math.round((hoveredLink.predicted_utilization || 0) * 100);
      const dirText = hoveredLink.directed
        ? `${hoveredLink.directed_from} → ${hoveredLink.directed_to} (Directed)`
        : `${hoveredLink.source || hoveredLink.u} ↔ ${hoveredLink.target || hoveredLink.v}`;
      this.showTooltip(relX, relY, `
        <strong>Link ${hoveredLink.id}</strong> (${dirText})<br>
        Status: <span class="${hoveredLink.status === 'active' ? 'text-success' : 'text-danger'}">${hoveredLink.status.toUpperCase()}</span><br>
        Load: <strong>${(hoveredLink.current_load_mbps || 0).toFixed(1)}</strong> / ${hoveredLink.capacity_mbps || hoveredLink.capacity || 100} Mbps<br>
        Current Util (U): <strong>${uPct}%</strong> &bull; Predicted (Û): <strong class="text-warning">${uHatPct}%</strong><br>
        Centrality (C): <strong>${(hoveredLink.centrality || 0).toFixed(3)}</strong> &bull; Burst (B): <strong>${(hoveredLink.burst_trend || 0).toFixed(3)}</strong><br>
        Dynamic Potential φ: <strong class="text-info">${(hoveredLink.potential || 0).toFixed(3)}</strong><br>
        Latency: ${(hoveredLink.effective_latency_ms || 0).toFixed(1)} ms
      `);
      return;
    }

    this.hoveredObject = null;
    this.canvas.style.cursor = this.mode === 'add_node' ? 'copy' : (this.mode === 'add_edge' ? 'crosshair' : 'default');
    if (this.tooltip) this.tooltip.style.display = 'none';
  }

  handleMouseUp(x, y) {
    if (this.draggingNode) {
      const node = this.draggingNode;
      const moved = this.dragMoved;
      this.draggingNode = null;
      this.dragMoved = false;
      if (moved && !this.options.readOnly) {
        if (this.options.onNodeMoved) this.options.onNodeMoved(node);
        if (this.options.emitWindowEvents) {
          window.dispatchEvent(new CustomEvent('node-moved', {
            detail: { node_id: node.id, x: node.x, y: node.y }
          }));
        }
      }
      return;
    }

    if (this.connectSourceNode) {
      const targetNode = this.findNodeAt(x, y);
      if (targetNode && targetNode.id !== this.connectSourceNode.id && !this.options.readOnly) {
        const src = this.connectSourceNode.id;
        const dst = targetNode.id;
        this.connectSourceNode = null;
        if (this.options.onAddLink) this.options.onAddLink(src, dst, this.connectDirected);
        if (this.options.emitWindowEvents) {
          window.dispatchEvent(new CustomEvent('canvas-add-link', {
            detail: { source: src, target: dst, directed: this.connectDirected }
          }));
        }
      }
    }
  }

  selectNode(node) {
    this.selectedNode = node;
    this.selectedLink = null;
    if (this.options.onSelect) this.options.onSelect('node', node);
    if (this.options.emitWindowEvents) {
      window.dispatchEvent(new CustomEvent('node-selected', { detail: node }));
    }
    window.dispatchEvent(new CustomEvent('object-selected', {
      detail: { instanceId: this.options.instanceId, type: 'node', id: node.id, object: node }
    }));
  }

  selectLink(link) {
    this.selectedLink = link;
    this.selectedNode = null;
    if (this.options.onSelect) this.options.onSelect('link', link);
    if (this.options.emitWindowEvents) {
      window.dispatchEvent(new CustomEvent('link-selected', { detail: link }));
    }
    window.dispatchEvent(new CustomEvent('object-selected', {
      detail: { instanceId: this.options.instanceId, type: 'link', id: link.id, object: link }
    }));
  }

  clearSelection() {
    this.selectedNode = null;
    this.selectedLink = null;
    this.connectSourceNode = null;
    if (this.options.onSelect) this.options.onSelect(null, null);
    if (this.options.emitWindowEvents) {
      window.dispatchEvent(new CustomEvent('selection-cleared'));
    }
  }

  updateData(topologyData, linksData, flowsData) {
    if (topologyData) {
      this.rawTopology = topologyData;
      const r = this.nodeRadius || 20;
      this.nodes = (topologyData.nodes || []).map(n => {
        const pt = this.toScreen(n.x, n.y);
        return {
          ...n,
          screenX: pt.x,
          screenY: pt.y,
          radius: r
        };
      });
      this.links = (topologyData.links || []).map(l => ({ ...l }));

      // Preserve selection references if still present
      if (this.selectedNode) {
        this.selectedNode = this.nodes.find(n => n.id === this.selectedNode.id) || null;
      }
      if (this.selectedLink) {
        this.selectedLink = this.links.find(l => l.id === this.selectedLink.id) || null;
      }
    }

    if (linksData) {
      const linkMap = {};
      if (Array.isArray(linksData)) {
        linksData.forEach(l => { linkMap[l.id] = l; });
      } else {
        Object.values(linksData).forEach(l => { linkMap[l.id] = l; });
      }

      this.links = this.links.map(l => {
        const live = linkMap[l.id] || {};
        return {
          ...l,
          capacity_mbps: live.capacity_mbps !== undefined ? live.capacity_mbps : (l.capacity_mbps || l.capacity || 100),
          base_latency_ms: live.base_latency_ms !== undefined ? live.base_latency_ms : (l.base_latency_ms || l.base_latency || 5),
          utilization: live.utilization !== undefined ? live.utilization : (l.utilization || 0),
          predicted_utilization: live.predicted_utilization !== undefined ? live.predicted_utilization : (l.predicted_utilization || 0),
          centrality: live.centrality !== undefined ? live.centrality : (l.centrality || 0),
          burst_trend: live.burst_trend !== undefined ? live.burst_trend : (l.burst_trend || 0),
          potential: live.potential !== undefined ? live.potential : (l.potential || 0),
          current_load_mbps: live.current_load_mbps !== undefined ? live.current_load_mbps : (l.current_load_mbps || 0),
          effective_latency_ms: live.effective_latency_ms !== undefined ? live.effective_latency_ms : (l.effective_latency_ms || l.base_latency),
          loss_ratio: live.loss_ratio !== undefined ? live.loss_ratio : (l.loss_ratio || 0),
          status: live.status || l.status || 'active',
          directed: live.directed !== undefined ? live.directed : !!l.directed,
          directed_from: live.directed_from !== undefined ? live.directed_from : l.directed_from,
          directed_to: live.directed_to !== undefined ? live.directed_to : l.directed_to,
        };
      });

      if (this.selectedLink) {
        this.selectedLink = this.links.find(l => l.id === this.selectedLink.id) || null;
      }
    }

    if (flowsData) {
      this.flows = Array.isArray(flowsData) ? flowsData : Object.values(flowsData);
      // Sync node roles dynamically from active flows
      const srcSet = new Set(this.flows.filter(f => f.is_active).map(f => f.source));
      const dstSet = new Set(this.flows.filter(f => f.is_active).map(f => f.destination));
      this.nodes.forEach(n => {
        const isS = srcSet.has(n.id);
        const isD = dstSet.has(n.id);
        n.role = (isS && isD) ? 'both' : (isS ? 'source' : (isD ? 'destination' : 'normal'));
      });
      if (this.animationEnabled) {
        this.syncPackets(true);
      } else {
        this.packets = [];
      }
    }
  }

  syncPackets(burst = false) {
    if (!this.animationEnabled) return;
    const activeFlows = this.flows.filter(
      f => f.path && f.path.length > 1 && f.is_active && (f.current_rate_mbps === undefined || f.current_rate_mbps > 0)
    );
    if (activeFlows.length === 0) return;

    const maxPackets = Math.min(48, Math.max(12, activeFlows.length * 3));
    const spawnCount = burst ? Math.min(6, activeFlows.length) : 1;

    for (let s = 0; s < spawnCount; s++) {
      if (this.packets.length >= maxPackets) break;
      const flow = activeFlows[Math.floor(Math.random() * activeFlows.length)];
      this.packets.push({
        flowId: flow.flow_id,
        path: flow.path,
        hopIndex: 0,
        progress: burst ? Math.random() * 0.4 : 0.0,
        speed: 0.035 + Math.random() * 0.025,
        isCongested: (flow.path_loss_ratio > 0.05)
      });
    }
  }

  startAnimationLoop() {
    const loop = () => {
      this.frameCount++;
      if (this.animationEnabled && this.frameCount % 8 === 0 && this.flows.length > 0) {
        this.syncPackets(false);
      }
      this.render();
      this.animationFrameId = requestAnimationFrame(loop);
    };
    this.animationFrameId = requestAnimationFrame(loop);
  }

  _isEdgeInPath(pathArr, uId, vId) {
    if (!pathArr || pathArr.length < 2) return false;
    for (let i = 0; i < pathArr.length - 1; i++) {
      const a = pathArr[i];
      const b = pathArr[i + 1];
      if ((a === uId && b === vId) || (a === vId && b === uId)) return true;
    }
    return false;
  }

  _isEdgeInHighlightedPath(uId, vId) {
    return this._isEdgeInPath(this.highlightedPath, uId, vId);
  }

  render() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.drawBackgroundGrid(ctx);

    if (this.nodes.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '600 15px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Empty Topology Canvas', this.canvas.width / 2, this.canvas.height / 2 - 12);
      ctx.fillStyle = '#64748b';
      ctx.font = '13px Inter, sans-serif';
      ctx.fillText('Select "+ Add Node" (or double-click) to place routers, then drag between nodes to connect them.', this.canvas.width / 2, this.canvas.height / 2 + 14);
      return;
    }

    // 1. Draw Links
    this.links.forEach(link => {
      const uId = link.source || link.u;
      const vId = link.target || link.v;
      const uNode = this.nodes.find(n => n.id === uId);
      const vNode = this.nodes.find(n => n.id === vId);
      if (!uNode || !vNode) return;

      const isSelected = this.selectedLink && this.selectedLink.id === link.id;
      const isHighlighted = this._isEdgeInHighlightedPath(uId, vId);
      const isPrevRoute = this._isEdgeInPath(this.previousPath, uId, vId);

      // Previous route dashed magenta trail when GPAR reroutes
      if (isPrevRoute && !isHighlighted) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(uNode.screenX, uNode.screenY);
        ctx.lineTo(vNode.screenX, vNode.screenY);
        ctx.strokeStyle = 'rgba(217, 70, 239, 0.55)';
        ctx.lineWidth = 7;
        ctx.setLineDash([7, 5]);
        ctx.stroke();
        ctx.restore();
      }

      // Selection or Highlight underglow
      if (isSelected || isHighlighted) {
        ctx.beginPath();
        ctx.moveTo(uNode.screenX, uNode.screenY);
        ctx.lineTo(vNode.screenX, vNode.screenY);
        ctx.strokeStyle = isSelected ? 'rgba(56, 189, 248, 0.7)' : 'rgba(250, 204, 21, 0.65)';
        ctx.lineWidth = 11;
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.moveTo(uNode.screenX, uNode.screenY);
      ctx.lineTo(vNode.screenX, vNode.screenY);

      if (link.status === 'failed') {
        ctx.strokeStyle = '#64748b';
        ctx.lineWidth = 3;
        ctx.setLineDash([6, 6]);
        ctx.stroke();
        ctx.setLineDash([]);

        const midX = (uNode.screenX + vNode.screenX) / 2;
        const midY = (uNode.screenY + vNode.screenY) / 2;
        ctx.fillStyle = '#ef4444';
        ctx.font = 'bold 12px monospace';
        ctx.textAlign = 'center';
        ctx.fillText('✕ FAIL', midX, midY + 4);
      } else {
        const u = link.utilization || 0;
        const uHat = link.predicted_utilization || 0;
        let color = '#10b981';
        let glowColor = 'rgba(16, 185, 129, 0.3)';

        if (u >= 0.75) {
          color = '#ef4444';
          glowColor = 'rgba(239, 68, 68, 0.5)';
        } else if (u >= 0.50) {
          color = '#f59e0b';
          glowColor = 'rgba(245, 158, 11, 0.4)';
        }

        ctx.strokeStyle = color;
        ctx.lineWidth = Math.min(8, Math.max(2.5, 2 + u * 6));
        ctx.shadowColor = glowColor;
        ctx.shadowBlur = u >= 0.75 ? 12 : 4;
        ctx.stroke();
        ctx.shadowBlur = 0;

        // Draw directed arrow if link is directed
        if (link.directed) {
          const fromNode = link.directed_from === vId ? vNode : uNode;
          const toNode = fromNode === uNode ? vNode : uNode;
          this.drawArrowHead(ctx, fromNode.screenX, fromNode.screenY, toNode.screenX, toNode.screenY, toNode.radius + 6, color);
        }

        // Draw utilization badge
        const midX = (uNode.screenX + vNode.screenX) / 2;
        const midY = (uNode.screenY + vNode.screenY) / 2;
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(midX - 17, midY - 9, 34, 16);
        ctx.strokeStyle = isSelected ? '#38bdf8' : color;
        ctx.lineWidth = isSelected ? 2 : 1;
        ctx.strokeRect(midX - 17, midY - 9, 34, 16);
        ctx.fillStyle = '#f8fafc';
        ctx.font = '10px JetBrains Mono, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(`${Math.round(u * 100)}%`, midX, midY + 3);

        // Predicted congestion warning indicator when U_hat >= 70% ahead of current U
        if (uHat >= 0.70 && u < 0.75) {
          ctx.fillStyle = '#f59e0b';
          ctx.font = 'bold 10px JetBrains Mono, monospace';
          ctx.fillText('▲Û', midX, midY - 12);
        }
      }
    });

    // Draw rubber-band edge preview while connecting nodes
    if (this.connectSourceNode) {
      ctx.beginPath();
      ctx.moveTo(this.connectSourceNode.screenX, this.connectSourceNode.screenY);
      ctx.lineTo(this.pointerX, this.pointerY);
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2.5;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
      if (this.connectDirected) {
        this.drawArrowHead(ctx, this.connectSourceNode.screenX, this.connectSourceNode.screenY, this.pointerX, this.pointerY, 4, '#38bdf8');
      }
    }

    // 2. Draw Packet Particles (only when simulation is actively running)
    if (this.animationEnabled) {
      this.renderPackets(ctx);
    }

    // 3. Draw Nodes (Routers)
    this.nodes.forEach(node => {
      const isSelected = (this.selectedNode && this.selectedNode.id === node.id) || (this.connectSourceNode && this.connectSourceNode.id === node.id);
      const isHovered = this.hoveredObject && this.hoveredObject.id === node.id;
      const role = node.role || 'normal';

      // Selected halo
      if (isSelected) {
        ctx.beginPath();
        ctx.arc(node.screenX, node.screenY, node.radius + 9, 0, Math.PI * 2);
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Role ring color
      let ringColor = '#3b82f6';
      let glowBg = 'rgba(30, 41, 59, 0.4)';
      if (role === 'source') {
        ringColor = '#10b981';
        glowBg = 'rgba(16, 185, 129, 0.22)';
      } else if (role === 'destination') {
        ringColor = '#f59e0b';
        glowBg = 'rgba(245, 158, 11, 0.25)';
      } else if (role === 'both') {
        ringColor = '#a855f7';
        glowBg = 'rgba(168, 85, 247, 0.25)';
      }

      ctx.beginPath();
      ctx.arc(node.screenX, node.screenY, node.radius + 5, 0, Math.PI * 2);
      ctx.fillStyle = isSelected ? 'rgba(56, 189, 248, 0.35)' : (isHovered ? 'rgba(99, 102, 241, 0.3)' : glowBg);
      ctx.fill();

      ctx.beginPath();
      ctx.arc(node.screenX, node.screenY, node.radius, 0, Math.PI * 2);
      ctx.fillStyle = '#0f172a';
      ctx.fill();
      ctx.strokeStyle = isSelected ? '#38bdf8' : ringColor;
      ctx.lineWidth = isSelected ? 3 : 2.2;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(node.screenX, node.screenY, node.radius - 8, 0, Math.PI * 2);
      ctx.fillStyle = '#1e293b';
      ctx.fill();

      // Node ID
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 11px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(node.id, node.screenX, node.screenY + 4);

      // Role badge above node
      if (role !== 'normal') {
        const tag = role === 'both' ? 'SRC/DST' : (role === 'source' ? 'SRC' : 'DST');
        ctx.fillStyle = ringColor;
        ctx.font = 'bold 9px JetBrains Mono, monospace';
        ctx.fillText(tag, node.screenX, node.screenY - node.radius - 6);
      }

      // Label below
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '10px Inter, sans-serif';
      ctx.fillText(node.name || '', node.screenX, node.screenY + node.radius + 14);
    });
  }

  drawArrowHead(ctx, x1, y1, x2, y2, offsetFromTarget, color) {
    const angle = Math.atan2(y2 - y1, x2 - x1);
    const tipX = x2 - Math.cos(angle) * offsetFromTarget;
    const tipY = y2 - Math.sin(angle) * offsetFromTarget;
    const size = 9;

    ctx.save();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(tipX, tipY);
    ctx.lineTo(tipX - size * Math.cos(angle - Math.PI / 6), tipY - size * Math.sin(angle - Math.PI / 6));
    ctx.lineTo(tipX - size * Math.cos(angle + Math.PI / 6), tipY - size * Math.sin(angle + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  renderPackets(ctx) {
    for (let i = this.packets.length - 1; i >= 0; i--) {
      const p = this.packets[i];
      const uId = p.path[p.hopIndex];
      const vId = p.path[p.hopIndex + 1];

      const uNode = this.nodes.find(n => n.id === uId);
      const vNode = this.nodes.find(n => n.id === vId);

      if (!uNode || !vNode) {
        this.packets.splice(i, 1);
        continue;
      }

      p.progress += p.speed;
      if (p.progress >= 1.0) {
        p.progress = 0.0;
        p.hopIndex++;
        if (p.hopIndex >= p.path.length - 1) {
          this.packets.splice(i, 1);
          continue;
        }
      }

      const px = uNode.screenX + (vNode.screenX - uNode.screenX) * p.progress;
      const py = uNode.screenY + (vNode.screenY - uNode.screenY) * p.progress;

      ctx.beginPath();
      ctx.arc(px, py, 4, 0, Math.PI * 2);
      ctx.fillStyle = p.isCongested ? '#ef4444' : '#38bdf8';
      ctx.shadowColor = p.isCongested ? '#ef4444' : '#38bdf8';
      ctx.shadowBlur = 8;
      ctx.fill();
      ctx.shadowBlur = 0;
    }
  }

  drawBackgroundGrid(ctx) {
    const step = 30;
    ctx.strokeStyle = 'rgba(51, 65, 85, 0.15)';
    ctx.lineWidth = 0.5;

    for (let x = 0; x < this.canvas.width; x += step) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, this.canvas.height);
      ctx.stroke();
    }
    for (let y = 0; y < this.canvas.height; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(this.canvas.width, y);
      ctx.stroke();
    }
  }

  showTooltip(relX, relY, htmlContent) {
    if (!this.tooltip || !this.canvas.parentElement) return;
    this.tooltip.innerHTML = htmlContent;
    this.tooltip.style.display = 'block';

    const parentW = this.canvas.parentElement.clientWidth;
    const parentH = this.canvas.parentElement.clientHeight;
    const tipW = this.tooltip.offsetWidth || 220;
    const tipH = this.tooltip.offsetHeight || 130;

    let left = relX + 14;
    let top = relY + 14;
    if (left + tipW > parentW - 10) left = Math.max(8, relX - tipW - 14);
    if (top + tipH > parentH - 10) top = Math.max(8, relY - tipH - 14);

    this.tooltip.style.left = `${left}px`;
    this.tooltip.style.top = `${top}px`;
  }

  distanceToSegment(px, py, x1, y1, x2, y2) {
    const l2 = (x2 - x1) ** 2 + (y2 - y1) ** 2;
    if (l2 === 0) return Math.sqrt((px - x1) ** 2 + (py - y1) ** 2);
    let t = ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / l2;
    t = Math.max(0, Math.min(1, t));
    const projX = x1 + t * (x2 - x1);
    const projY = y1 + t * (y2 - y1);
    return Math.sqrt((px - projX) ** 2 + (py - projY) ** 2);
  }
}

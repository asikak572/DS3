const { MapboxOverlay, ScatterplotLayer, IconLayer, PolygonLayer, TextLayer } = deck;


const map = new maplibregl.Map({
    container: 'map',
    style: `https://api.maptiler.com/maps/streets-v2/style.json?key=MEBnUZTMJCPz5v3z2gob`,
    center: [-0.1276, 51.5074],
    zoom: 17,
    pitch: 50,
    antialias: true
});

const deckOverlay = new MapboxOverlay({ layers: [] });
map.addControl(deckOverlay);
// Add navigation control — compass button enables map rotation
map.addControl(new maplibregl.NavigationControl({
    showCompass: true,
    showZoom: true,
    visualizePitch: true   // shows tilt indicator on compass
}), 'top-right');

// Allow right-click drag to rotate + Ctrl+drag to tilt
map.dragRotate.enable();
map.touchZoomRotate.enableRotation();

const ATLAS_MAPPING = { marker: {x: 0, y: 0, width: 128, height: 128, mask: true} };

// 2. PHYSICS CONSTANTS (The 82-Rule)
const PHYSICAL_GATE_WIDTH = 2.5; // meters
const BOUNDARY_LAYER = 0.3; // meters
const W_EFF = PHYSICAL_GATE_WIDTH - BOUNDARY_LAYER; // Effective Width = 2.2m
const FLOW_CONST_NORMAL = 82; // pax/m/min
const FLOW_CONST_DENSE = 40; // pax/m/min (Pinch effect)


let agents = [];
let entryPoints = [];
let exitPoints = [];
let barricadePoints = [];
let targetPolygon = []; 
let polygonBounds = null; // Used for quick collision/boundary checks
let zones = [];
let simulationLogs = [];
// ===== Crowd Statistics Counters =====
let totalEntered = 0;   // people who came inside venue
let totalExited  = 0;   // people who left through exits

let isDrawingBox = false;
let startBoxCoord = null;
let currentBoxArea = []; // Temporary visual for the box being drawn

/* ================= SIMULATION TIME SYSTEM ================= */

// virtual simulation time (seconds)
let simTimeSec = 0;

// used to calculate frame time
let lastFrameTime = null;

// time scaling
const TIME_SCALE = 10; // 1 real sec = 10 simulated sec

// user configured timings
let arrivalDurationMin = 0;
let eventDurationMin = 0;

// event state flags
let arrivalsClosed = false;
let eventEnded = false;

/* ================= GATE CONTROL SYSTEM ================= */

// convert coordinates into gate objects
let gateCounter = 1;

function createGate(coord, type){
    return {
        id: gateCounter++,   // unique gate number
        pos: coord,
        type: type,
        open: true
    };
}

function getOpenEntries(){
    return entryPoints.filter(g => g.open);
}

function getOpenExits(){
    return exitPoints.filter(g => g.open);
}

function getNearestOpenExit(position){
    const openExits = getOpenExits();
    if(openExits.length === 0) return null;

    let best = null;
    let bestDist = Infinity;

    for(let g of openExits){
        const dx = g.pos[0] - position[0];
        const dy = g.pos[1] - position[1];
        const d = dx*dx + dy*dy;
        if(d < bestDist){
            bestDist = d;
            best = g;
        }
    }
    return best;
}
function chooseExitHumanLike(position){

    const openExits = getOpenExits();
    if(openExits.length === 0) return null;

    // compute weights
    let weighted = [];
    let totalWeight = 0;

    for(let g of openExits){

        const dx = g.pos[0] - position[0];
        const dy = g.pos[1] - position[1];
        const dist = Math.sqrt(dx*dx + dy*dy);

        // inverse distance probability
        const weight = 1 / (dist + 0.00005);

        weighted.push({gate:g, weight:weight});
        totalWeight += weight;
    }

    // roulette wheel selection
    let r = Math.random() * totalWeight;

    for(let w of weighted){
        r -= w.weight;
        if(r <= 0) return w.gate;
    }

    return weighted[0].gate;
}

let isRunning = false;
let editMode = null;
let startTime = 0;
let lastLogTime = 0;


let targetN = 1000; 
let agentsSpawnedCount = 0;
let ingressDurationSec = 600; 


// NEW — replace with this:
const routeCache = new Map();
const routeQueue = [];
const pendingCallbacks = new Map(); // KEY FIX: groups agents sharing the same route
let activeRequests = 0;
const MAX_CONCURRENT_REQUESTS = 20; // Increased for mass exit phase

function queueRouteRequest(start, end, callback) {
    const sx = start[0].toFixed(3);
    const sy = start[1].toFixed(3);
    const ex = end[0].toFixed(3);
    const ey = end[1].toFixed(3);
    const cacheKey = `${sx},${sy}-${ex},${ey}`;

    // Cache hit — instant path, no queue needed
    if (routeCache.has(cacheKey)) {
        callback(routeCache.get(cacheKey));
        return;
    }

    // KEY FIX: If an OSRM request for this exact key is already in-flight,
    // just register this agent's callback. Don't queue a duplicate request.
    if (pendingCallbacks.has(cacheKey)) {
        pendingCallbacks.get(cacheKey).push(callback);
        return;
    }

    // Truly new request — register callback and queue one OSRM call
    pendingCallbacks.set(cacheKey, [callback]);
    routeQueue.push({ start, end, cacheKey });
    processRouteQueue();
}

// NEW — replace with this:
async function processRouteQueue() {
    if (activeRequests >= MAX_CONCURRENT_REQUESTS || routeQueue.length === 0) return;
    activeRequests++;
    const req = routeQueue.shift();

    // Fire all waiting callbacks from cache if already resolved
    if (routeCache.has(req.cacheKey)) {
        const path = routeCache.get(req.cacheKey);
        (pendingCallbacks.get(req.cacheKey) || []).forEach(cb => cb(path));
        pendingCallbacks.delete(req.cacheKey);
        activeRequests--;
        processRouteQueue();
        return;
    }

    try {
        const url = `https://router.project-osrm.org/route/v1/walking/${req.start[0]},${req.start[1]};${req.end[0]},${req.end[1]}?overview=full&geometries=geojson`;
        const response = await fetch(url);
        const data = await response.json();

        const callbacks = pendingCallbacks.get(req.cacheKey) || [];
        if (data.routes?.[0]) {
            const path = data.routes[0].geometry.coordinates;
            routeCache.set(req.cacheKey, path);
            callbacks.forEach(cb => cb(path)); 
        } else {
            callbacks.forEach(cb => cb([req.start, req.end])); 
        }
        pendingCallbacks.delete(req.cacheKey);
    } catch (e) {
        routeQueue.push(req); 
    } finally {
        activeRequests--;
        setTimeout(processRouteQueue, 50); 
    }
}

function getEffectiveFlowRate(density) {
    
    const constant = density > 3.0 ? FLOW_CONST_DENSE : FLOW_CONST_NORMAL;
    
    return W_EFF * constant; 
}

function calculateSafetyMetrics() {
    if (getOpenExits().length === 0) return;
    
  
    const qPerExit = W_EFF * FLOW_CONST_NORMAL; 
    const openExitCount = getOpenExits().length;
    if(openExitCount===0) return;
    const totalQ = qPerExit * openExitCount;
    
    
    const tClearMin = targetN / totalQ;
    
    const disp = document.getElementById('clearance-display');
    const warn = document.getElementById('hazard-warning');
    
    disp.innerText = tClearMin.toFixed(1) + " min";
    
    
    if (tClearMin > 10) {
        disp.className = "risk-high";
        warn.style.display = "block";
    } else {
        disp.className = "risk-low";
        warn.style.display = "none";
    }
}

function generateZones() {
    zones = [];
    if (!polygonBounds || entryPoints.length === 0 || exitPoints.length === 0) return;
            const all = [
           ...targetPolygon,
            ...entryPoints.map(g=>g.pos),
            ...exitPoints.map(g=>g.pos)
        ];
    let minX=Infinity, maxX=-Infinity, minY=Infinity, maxY=-Infinity;
    all.forEach(p => { 
        if(p[0]<minX)minX=p[0]; if(p[0]>maxX)maxX=p[0];
        if(p[1]<minY)minY=p[1]; if(p[1]>maxY)maxY=p[1];
    });
    const pad = 0.0005, size=0.0003;
    let id=1;
    for(let x=minX-pad; x<=maxX+pad; x+=size) {
        for(let y=minY-pad; y<=maxY+pad; y+=size) {
            zones.push({
                id: `z_${id}`, displayId: `Z${id++}`,
                polygon: [[x,y],[x+size,y],[x+size,y+size],[x,y+size]],
                bounds: {minX:x, maxX:x+size, minY:y, maxY:y+size},
                center: [x+size/2, y+size/2],
                agentCount:0, prevAgentCount:0, inflow:0, outflow:0, 
                speeds:[], headings:[], density:0
            });
        }
    }
}

function getZone(pos) {
    if(!pos) return null;
    return zones.find(z => pos[0]>=z.bounds.minX && pos[0]<z.bounds.maxX && pos[1]>=z.bounds.minY && pos[1]<z.bounds.maxY);
}


function animate(time) {
            // ---------- SIMULATION CLOCK ----------
        if(isRunning){

            if(lastFrameTime === null) lastFrameTime = time;

            const deltaReal = (time - lastFrameTime)/1000;
            lastFrameTime = time;

            // advance virtual time
            simTimeSec += deltaReal * TIME_SCALE;

            updateClockDisplay();
            updatePhaseLabel();
        }
        else{
            lastFrameTime = null;
        }
    if (isRunning) {
        handleIngress(time);
        moveAgents();
        updateMetrics(time);
        logData(time);
        /* --------- SIMULATION END CHECK --------- */
        if(eventEnded && agents.length === 0){
            isRunning = false;

            setTimeout(()=>{
                alert("Simulation Ended Successfully.\nAll attendees have exited safely.");
            },200);
        }
    }
    renderLayers();
    requestAnimationFrame(animate);
}

function handleIngress(time) {
        const arrivalEnd = arrivalDurationMin * 60;
    const eventEnd  = (arrivalDurationMin + eventDurationMin) * 60;

    /* -------- ARRIVAL PHASE CONTROL -------- */

    // EXIT PHASE → NO arrivals
    if(simTimeSec >= eventEnd){
        return;
    }

    // EVENT RUNNING PHASE → only 5% late arrivals
    if(simTimeSec > arrivalEnd){
        if(Math.random() > 0.05) return;
    }
    let lateFactor = 1;

    if(simTimeSec > arrivalEnd){
        lateFactor = 0.15; // strongly reduce arrival speed
    }

    // ARRIVAL PHASE → normal arrivals
    if (getOpenEntries().length === 0) return;
    
    
    const elapsedSec = simTimeSec;
    if (agentsSpawnedCount >= targetN) return; 

    
        const arrivalDurationSec = arrivalDurationMin * 60;

    const mu = arrivalDurationSec * 0.5;   // peak at middle of arrival window
    const sigma = arrivalDurationSec * 0.2; // spread of crowd arrival
    
    // Gaussian function: f(t)
    const exp = Math.exp( -Math.pow(elapsedSec - mu, 2) / (2 * Math.pow(sigma, 2)) );
    let instantaneousRate = (1 / (sigma * Math.sqrt(2 * Math.PI))) * exp;
    

    let demandPerSec = instantaneousRate * targetN;
    
  
    let bottlenecks = 0;
    zones.forEach(z => { if(z.density > 3.0) bottlenecks++; });
    
  
    const currentQ = bottlenecks > 2 ? getEffectiveFlowRate(4.0) : getEffectiveFlowRate(1.0);
   const maxPaxPerSec = (currentQ * getOpenEntries().length) / 60;


    let actualSpawnRate = Math.min(demandPerSec, maxPaxPerSec) * lateFactor;
    
   
    // Spawn multiple people per frame based on rate
        let spawnCount = Math.floor(actualSpawnRate * 0.2); // 0.2 = ~5 frames per sec equivalent

        for(let i=0; i<spawnCount; i++){
            spawnAgent();
        }

        // fractional probability
        if(Math.random() < (actualSpawnRate*0.2 - spawnCount)){
            spawnAgent();
        }
    
    document.getElementById('stat-flow').innerText = (actualSpawnRate * 60).toFixed(0);
}

function spawnAgent() {
   
    if (agentsSpawnedCount >= targetN) return;
    
    const openEntries = getOpenEntries();
    if(openEntries.length === 0) return;
    agentsSpawnedCount++;

    const entryGate = openEntries[Math.floor(Math.random() * openEntries.length)];
    const destX = polygonBounds.minX + Math.random() * (polygonBounds.maxX - polygonBounds.minX);
    const destY = polygonBounds.minY + Math.random() * (polygonBounds.maxY - polygonBounds.minY);
    queueRouteRequest(entryGate.pos, [destX, destY], (path) => {

            // ENTRY CLOSED after request? cancel spawn
            if (!entryGate.open) return;

            if (!isRunning) return;

            agents.push({
                pos: [...entryGate.pos],
                path: path,
                pathIndex: 0,
                rerouting: false,
                assignedExit: null,
                state: 'goingToVenue',
                stayUntil: 0,
                arrivedAtVenue: false,
                speed: (0.000015 * (Math.random()*0.4 + 0.8)),
                currentZone: null,
                id: Math.random().toString(36).substr(2,5)
            });

            
            totalEntered++;
            document.getElementById('stat-entered').innerText = totalEntered;
            document.getElementById('stat-total').innerText = agents.length;
        });
        }

function moveAgents() {
    if (targetPolygon.length < 3) return;
    zones.forEach(z => { z.inflow = 0; z.outflow = 0; });

       const attendingCount = agents.filter(a => a.state === 'attending').length;

    for (let i = agents.length - 1; i >= 0; i--) {
        const a = agents[i];
       
             // leaving decision
    // 1. CLEAN LEAVING DECISION (Put this at the top of the loop, right below HUMAN DECISION RECONSIDERATION)
        if(a.state === 'attending'){
            // Just wait until the pre-calculated stay time is reached!
            if(simTimeSec >= a.stayUntil){
                a.state = 'egress';
                const exitGate = chooseExitHumanLike(a.pos);
                if(exitGate){
                    a.assignedExit = exitGate;
                    queueRouteRequest(a.pos, exitGate.pos, (p)=>{
                        a.path = p;
                        a.pathIndex = 0;
                    });
                }
            }
            const currentZone = getZone(a.pos);
            
            let venueFillRatio = attendingCount / targetN;
            let crowdFriction = 1.0 - venueFillRatio; 
           // Keep them shuffling slightly so they spread out, until the venue is 99% packed!
            if (venueFillRatio < 0.99) {
                crowdFriction = Math.max(0.1, crowdFriction); 
            } else {
                crowdFriction = 0.0; // Entire crowd has entered, velocity becomes zero.
            }
            
            // If they need a spot to wander to inside the polygon
            if (!a.internalDestination) {
                const rx = polygonBounds.minX + Math.random() * (polygonBounds.maxX - polygonBounds.minX);
                const ry = polygonBounds.minY + Math.random() * (polygonBounds.maxY - polygonBounds.minY);
                a.internalDestination = [rx, ry];
            }
            
            // Move slowly towards internal destination
            const idx = a.internalDestination[0] - a.pos[0];
            const idy = a.internalDestination[1] - a.pos[1];
            const idist = Math.sqrt(idx*idx + idy*idy);
            
            if (idist < 0.00002) {
                a.internalDestination = null; // Reached spot, pick a new one next frame
            } else {
              a.pos[0] += (idx/idist) * (a.speed * 0.5 * crowdFriction);
            a.pos[1] += (idy/idist) * (a.speed * 0.5 * crowdFriction);
            a.vel = [(idx/idist) * a.speed * 0.5 * crowdFriction, 
                    (idy/idist) * a.speed * 0.5 * crowdFriction]; // ADD THIS
            }
            continue; // Stop moving while attending
        }
        
        // --- 1. STRICT REROUTING SYSTEM ---
       // --- REROUTE CHECK FIRST ---
// --- REROUTE CHECK FIRST ---
if (a.state === 'egress' && (!a.assignedExit || !a.assignedExit.open) && !a.rerouting) {

    const newExit = getNearestOpenExit(a.pos);

    if (newExit) {

        a.assignedExit = newExit;

        // prevent multiple reroute requests
        a.rerouting = true;

       

        queueRouteRequest(a.pos, newExit.pos, (p)=>{
            a.path = p;
            a.pathIndex = 0;

            // allow reroute again later if needed
            a.rerouting = false;
        });
    }

    continue;
}

// THEN check path
if (!a.path || a.pathIndex >= a.path.length) continue;

        const targetNode = a.path[a.pathIndex];
        
       
        let blocked = false;
        for(let b of barricadePoints) {
            const dx=b[0]-a.pos[0], dy=b[1]-a.pos[1];
            if (Math.sqrt(dx*dx+dy*dy) < 0.00005) { blocked = true; break; }
        }
        if (blocked) continue; 
        

        const dx = targetNode[0] - a.pos[0];
        const dy = targetNode[1] - a.pos[1];
        const dist = Math.sqrt(dx*dx + dy*dy);
        
        a.heading = Math.atan2(dy, dx) * (180/Math.PI);

        if (dist < 0.00008) {
    a.pathIndex++;

    if (a.pathIndex >= a.path.length) {

        // Reached target -> now go to exit
       // Agent reached the venue
      // 2. AGENT REACHES THE VENUE
        // 4. MICRO-PATHING AND WANDERING (Holding Capacity)
        if (a.state === 'goingToVenue') {
            // Check if agent is inside the polygon bounding box
            const inPolygon = polygonBounds && 
                              a.pos[0] >= polygonBounds.minX && a.pos[0] <= polygonBounds.maxX &&
                              a.pos[1] >= polygonBounds.minY && a.pos[1] <= polygonBounds.maxY;

            if (inPolygon) {
                a.state = 'attending';
                a.arrivedAtVenue = true;
                
                // Keep the exact departure time logic we added earlier here!
                const arrivalEnd = arrivalDurationMin * 60;
                const eventEnd = (arrivalDurationMin + eventDurationMin) * 60;
                const rand = Math.random();
                
                if (rand < 0.02) {
                    const eventDurationSec = eventEnd - arrivalEnd;
                    a.stayUntil = arrivalEnd + (Math.random() * eventDurationSec);
                    if (a.stayUntil < simTimeSec) a.stayUntil = simTimeSec + 60; 
                } 
                else if (rand < 0.97) {
                    a.stayUntil = eventEnd + (Math.random() * 30);
                } 
                else {
                    a.stayUntil = eventEnd + 30 + (Math.random() * 150);
                }
                
                // Initialize internal wandering
                a.internalDestination = null;
            } else {
                // Not in polygon yet, keep moving towards center
                // We fake a micro-path toward the center of the polygon
                  const rx = polygonBounds.minX + Math.random() * (polygonBounds.maxX - polygonBounds.minX);
                const ry = polygonBounds.minY + Math.random() * (polygonBounds.maxY - polygonBounds.minY);
                a.path = [[rx, ry]];
                a.pathIndex = 0;
            }
            continue;
        }
        // Reached exit -> remove agent from simulation
       else if (a.state === 'egress') {

    const openExit = getNearestOpenExit(a.pos);

    if(openExit && openExit === a.assignedExit && openExit.open){
        // Safe to exit
        agents.splice(i, 1);
        totalExited++;

        document.getElementById('stat-total').innerText = totalEntered - totalExited;
        document.getElementById('stat-exited').innerText = totalExited;

    } else {
        // Exit closed → force reroute
        const newExit = getNearestOpenExit(a.pos);

        if(newExit){
            a.assignedExit = newExit;
            a.path = null;
            a.rerouting = true;
            queueRouteRequest(a.pos, newExit.pos, (p)=>{
                a.path = p;
                a.pathIndex = 0;
                a.rerouting = false;
            });
        }
    }

    continue;
}
    }
}       
    else {
           a.pos[0] += (dx/dist) * a.speed;
            a.pos[1] += (dy/dist) * a.speed;
            a.vel = [(dx/dist) * a.speed, (dy/dist) * a.speed]; // ADD THIS
        }

        const z = getZone(a.pos);
        if (z && z.id !== a.currentZone) {
            if (a.currentZone) {
                const old = zones.find(oz=>oz.id===a.currentZone);
                if(old) old.outflow++;
            }
            z.inflow++;
            a.currentZone = z.id;
        }
    }
}

function updateMetrics(time) {
    let maxD = 0;
    zones.forEach(z => {
        z.prevAgentCount = z.agentCount;
        z.agentCount = agents.filter(a => a.currentZone === z.id).length;
        
        z.density = (z.agentCount / 1000) * 100; 
        if(z.density > maxD) maxD = z.density;
    });
}

function logData(time) {
    if (time - lastLogTime < 1000) return;
    lastLogTime = time;
    const t = ((time - startTime)/1000).toFixed(1);
    zones.forEach(z => {
        if (z.agentCount > 0) {
            simulationLogs.push({
                timestamp: t, zone: z.displayId, density: z.density.toFixed(2),
                flow: z.inflow 
            });
        }
    });
}

function refreshGateBoard(){

    const container = document.getElementById("gate-controls");
    container.innerHTML = "";

    const allGates = [...entryPoints, ...exitPoints];

    allGates.forEach(g => {

        const row = document.createElement("div");
        row.style.display="flex";
        row.style.justifyContent="space-between";
        row.style.marginBottom="6px";

        const label = document.createElement("span");
        label.innerText = `${g.type.toUpperCase()} ${g.id}`;

        const btn = document.createElement("button");
        btn.className="btn secondary";
        btn.style.padding="2px 8px";
        btn.innerText = g.open ? "OPEN" : "CLOSED";

        if(g.open){
            btn.style.borderColor="#00ff88";
            btn.style.color="#00ff88";
        }else{
            btn.style.borderColor="#ff4444";
            btn.style.color="#ff4444";
        }

        // NEW — replace with this:
        btn.onclick = ()=>{
            g.open = !g.open;
            agents.forEach(a=>{
                // Only reroute egress agents whose exit just closed, and not already rerouting
                if(a.state === 'egress' && a.assignedExit && !a.assignedExit.open && !a.rerouting){
                    const newExit = getNearestOpenExit(a.pos);
                    if(newExit){
                        a.assignedExit = newExit;
                        a.rerouting = true;                    // Prevents duplicate reroute from moveAgents()
                        
                        queueRouteRequest(a.pos, newExit.pos, (p)=>{
                            a.path = p;
                            a.pathIndex = 0;
                            a.rerouting = false;               // Allow future reroutes
                        });
                    }
                }
            });
            calculateSafetyMetrics();
            refreshGateBoard();
            renderLayers();
        };

        row.appendChild(label);
        row.appendChild(btn);
        container.appendChild(row);
    });
}

function renderLayers() {
    const showZones = document.getElementById('chk-zones').checked;
    const layers = [
        new PolygonLayer({
            id: 'zones', data: zones, getPolygon: d=>d.polygon,
            getFillColor: d => {
            // If zone is inside target polygon bounds, show NO heatmap color
            const insideVenue = polygonBounds &&
                d.center[0] >= polygonBounds.minX && d.center[0] <= polygonBounds.maxX &&
                d.center[1] >= polygonBounds.minY && d.center[1] <= polygonBounds.maxY;
            
            if (insideVenue) return [0, 0, 0, 0]; // Always transparent inside target area

            // Normal heatmap for all zones OUTSIDE target area
            if (d.density > 3.0) return [255, 0, 0, 150]; 
            if (d.density > 1.5) return [255, 165, 0, 100]; 
            if (d.agentCount > 0) return [0, 255, 100, 40];
            return [0, 0, 0, 0];
        },
            getLineColor: [0,0,0,50], getLineWidth: 1, visible: showZones,
            updateTriggers: { getFillColor: Date.now() }
        }),
        new TextLayer({
            id: 'labels', data: zones, getPosition: d=>[d.center[0],d.center[1],10],
            getText: d=>d.displayId, getSize: 12, getColor:[0,0,0],
            backgroundColor:[255,255,255,200], backgroundPadding:[2,2], billboard:true,
            visible: showZones && zones.some(z=>z.agentCount>0)
        }),
        new ScatterplotLayer({
            id: 'agents', 
            data: [...agents], 
            getPosition: d=>d.pos,
            // NEW — color by state:
            getFillColor: d => {
                if (d.state === 'goingToVenue')  return [0, 200, 255];    // Blue — arriving
                if (d.state === 'attending')     return [255, 219, 88];   // green — watching event
                if (d.state === 'egress')        return [255, 0, 0];     // red — leaving
                if (d.rerouting)                 return [255, 0, 80];      // Red — rerouting/stuck
                return [0, 0, 0];                                     // black — default
            },
            getRadius: 2, 
            radiusMinPixels: 3,
            updateTriggers: {
                getPosition: Date.now()
            }
        }),
        new PolygonLayer({
           id: 'target-area',
            // UPDATE THIS LINE: Use currentBoxArea if dragging, otherwise use finalized targetPolygon
            data: currentBoxArea.length > 0 ? [{polygon: currentBoxArea}] : (targetPolygon.length > 2 ? [{polygon: targetPolygon}] : []),
            getPolygon: d => d.polygon,
            getFillColor: [0, 100, 255, 50], 
            getLineColor: [0, 0, 255, 200],
            getLineWidth: 2,
            visible: true
        }),
        new IconLayer({
            id: 'icons',
            data: [
                ...entryPoints.map(g=>({p:g.pos,t:g.open?'e':'ec'})), ...exitPoints.map(g=>({p:g.pos,t:g.open?'x':'xc'})),
                ...barricadePoints.map(p=>({p,t:'b'})), 
            ],
            iconAtlas: 'https://raw.githubusercontent.com/visgl/deck.gl-data/master/website/icon-atlas.png',
            iconMapping: ATLAS_MAPPING, getIcon: d=>'marker', getPosition:d=>d.p,
            getSize: 35,
            getColor: d=>{
                if(d.t==='e') return [0,255,0];      // open entry
                if(d.t==='ec') return [120,120,120]; // closed entry
                if(d.t==='x') return [0,0,255];      // open exit
                if(d.t==='xc') return [80,80,80];    // closed exit
                if(d.t==='t') return [255,0,0];
                return [255,165,0];
            },
            getPixelOffset: [0,-20], billboard:true
        })
    ];
    deckOverlay.setProps({ layers });
}


document.getElementById('size-slider').addEventListener('input', (e) => {
    targetN = parseInt(e.target.value);
    document.getElementById('val-size').innerText = targetN;
    calculateSafetyMetrics(); 
});


document.getElementById('btn-add-100').onclick = () => {
    targetN += 100;
    document.getElementById('size-slider').value = Math.min(targetN, 5000);
    document.getElementById('val-size').innerText = targetN;
    calculateSafetyMetrics();
};

document.getElementById('btn-toggle').onclick = () => {
            arrivalDurationMin = parseFloat(document.getElementById("arrival-input").value);
        eventDurationMin = parseFloat(document.getElementById("event-input").value);

        if(isNaN(arrivalDurationMin) || arrivalDurationMin <= 0){
            alert("Enter valid arrival duration");
            return;
        }
        if(isNaN(eventDurationMin) || eventDurationMin <= 0){
            alert("Enter valid event duration");
            return;
        }

       
        eventEnded = false;
        arrivalsClosed = false;
    if(!polygonBounds || entryPoints.length===0 || exitPoints.length===0) return alert("Please set Entry, Target Area, and Exit points.");
    isRunning = !isRunning;
    const btn = document.getElementById('btn-toggle');
    btn.innerText = isRunning ? "STOP SIMULATION" : "RESUME";
    if(isRunning && zones.length===0) {
        generateZones();
        startTime = performance.now();
        calculateSafetyMetrics();
    }
};


document.getElementById('btn-export').onclick = () => {
    if (simulationLogs.length === 0) return alert("No Data");
    let csv = "time,zone,density,flow\n" + simulationLogs.map(r=>`${r.timestamp},${r.zone},${r.density},${r.flow}`).join('\n');
    const blob = new Blob([csv],{type:'text/csv'});
    const a = document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='safety_report.csv'; a.click();
};


async function search() {
    const q=document.getElementById('search-input').value; if(!q)return;
    try {
        const r=await fetch(`https://nominatim.openstreetmap.org/search?format=json&q=${q}`);
        const d=await r.json(); if(d[0]) map.flyTo({center:[d[0].lon,d[0].lat], zoom:17});
    } catch(e){}
}
function positionSuggestionBox(){

    const rect = searchInput.getBoundingClientRect();

    suggestionBox.style.left = rect.left + "px";
    suggestionBox.style.top = (rect.bottom + 4) + "px";
    suggestionBox.style.width = rect.width + "px";
}
/* ================= AUTOCOMPLETE SEARCH ================= */

const suggestionBox = document.getElementById("suggestions");
const searchInput = document.getElementById("search-input");

let debounceTimer = null;

searchInput.addEventListener("input", () => {

    const query = searchInput.value.trim();
    suggestionBox.innerHTML = "";

    if(query.length < 3) return;

    clearTimeout(debounceTimer);

    debounceTimer = setTimeout(async () => {

        try{
            positionSuggestionBox();
            suggestionBox.style.display = "block";
            // Photon API (best free autocomplete for OSM)
            const res = await fetch(
                `https://photon.komoot.io/api/?q=${encodeURIComponent(query)}&limit=6`
            );

            const data = await res.json();

            data.features.forEach(place => {

                const name = place.properties.name || "";
                const city = place.properties.city || place.properties.state || "";
                const country = place.properties.country || "";

                const label = `${name}, ${city}, ${country}`;

                const div = document.createElement("div");
                div.className = "suggestion-item";
                div.innerText = label;

                div.onclick = () => {
                    const [lon, lat] = place.geometry.coordinates;

                    map.flyTo({
                        center: [lon, lat],
                        zoom: 17
                    });

                    searchInput.value = label;
                    suggestionBox.innerHTML = "";
                    suggestionBox.style.display = "none";
                };

                suggestionBox.appendChild(div);
            });

        }catch(err){
            console.log("Suggestion error");
        }

    }, 300); // debounce typing
});


map.on('click', ()=>{
    suggestionBox.innerHTML = "";
});

document.addEventListener("DOMContentLoaded", () => {

    const setMode = (m) => {
        editMode = m;
        const mapContainer = document.getElementById('map');
        if (m) {
            mapContainer.classList.add('drawing-mode');
        } else {
            mapContainer.classList.remove('drawing-mode');
        }
    };

    document.getElementById('btn-entry').onclick = () => setMode('entry');
    document.getElementById('btn-target').onclick = () => setMode('target');
    document.getElementById('btn-exit').onclick = () => setMode('exit');
    document.getElementById('btn-barricade-set').onclick = () => setMode('bar-set');
    document.getElementById('btn-barricade-rem').onclick = () => setMode('bar-rem');

    document.getElementById('btn-reset').onclick = () => {
            totalEntered = 0;
            totalExited = 0;
            document.getElementById('stat-entered').innerText = 0;
            document.getElementById('stat-exited').innerText = 0;
            document.getElementById('stat-total').innerText = 0;
        isRunning=false;
        agents=[];
        agentsSpawnedCount=0;
        barricadePoints=[];
        // --- FIX: CLEAR POLYGONS COMPLETELY ---
    targetPolygon = [];
    polygonBounds = null;
    currentBoxArea = []; // Add this just in case you use the drag-to-draw feature
    // --------------------------------------
        zones=[];
        routeCache.clear();
        entryPoints = [];   
        exitPoints = [];  
      
        refreshGateBoard();
        
        simTimeSec = 0;
        eventEnded = false;
        arrivalsClosed = false;
        lastFrameTime = null;
         updateClockDisplay(); 
        document.getElementById('btn-toggle').innerText = "START SIMULATION"; 
        
        const phaseLabel = document.getElementById('phase-label');
        if(phaseLabel) phaseLabel.innerText = "Phase: Setup"; 
        
        // --- FIX: RESET EDIT MODE AND CURSOR ---
    editMode = null;
    document.getElementById('map').style.cursor = "grab";
    // ---------------------------------------
        pendingCallbacks.clear();
        gateCounter = 1;
        renderLayers();
        fetch('http://localhost:5000/reset', { method: 'POST' })
            .catch(() => console.warn("ML server not running"));
    };

    
});

map.on('mousedown', e => {
    if (editMode !== 'target') return;
    
    // Disable map panning so we can draw instead
    map.dragPan.disable();
    isDrawingBox = true;
    startBoxCoord = [e.lngLat.lng, e.lngLat.lat];
    currentBoxArea = []; // Reset visual
});

map.on('mousemove', e => {
    if (!isDrawingBox || editMode !== 'target') return;
    
    const endBoxCoord = [e.lngLat.lng, e.lngLat.lat];
    
    // Generate the 4 corners of the square box dynamically as they drag
    currentBoxArea = [
        [startBoxCoord[0], startBoxCoord[1]], // Top Left
        [endBoxCoord[0], startBoxCoord[1]],   // Top Right
        [endBoxCoord[0], endBoxCoord[1]],     // Bottom Right
        [startBoxCoord[0], endBoxCoord[1]]    // Bottom Left
    ];
    
    renderLayers(); // Re-render every frame so the user can see the box expanding!
});

map.on('mouseup', e => {
    if (!isDrawingBox || editMode !== 'target') return;
    
    isDrawingBox = false;
    map.dragPan.enable(); // Re-enable normal map dragging
    
    const endBoxCoord = [e.lngLat.lng, e.lngLat.lat];
    
    // Finalize the 4 corners of the polygon
    targetPolygon = [
        [startBoxCoord[0], startBoxCoord[1]],
        [endBoxCoord[0], startBoxCoord[1]],
        [endBoxCoord[0], endBoxCoord[1]],
        [startBoxCoord[0], endBoxCoord[1]]
    ];
    
    // Automatically calculate bounds
    polygonBounds = {
        minX: Math.min(startBoxCoord[0], endBoxCoord[0]),
        maxX: Math.max(startBoxCoord[0], endBoxCoord[0]),
        minY: Math.min(startBoxCoord[1], endBoxCoord[1]),
        maxY: Math.max(startBoxCoord[1], endBoxCoord[1])
    };
    
    currentBoxArea = []; // Clear the temp drawing visual
    
    // Auto-turn off drawing mode so they don't accidentally draw another one
    editMode = null; 
    document.getElementById('map').classList.remove('drawing-mode');
    
    renderLayers();
});

map.on('click', e => {
    if(!editMode || editMode === 'target') return; // Ignore if drawing a box or not editing
    
    const c = [e.lngLat.lng, e.lngLat.lat];
    
    if(editMode==='entry') {
        entryPoints.push(createGate(c,'entry'));
        calculateSafetyMetrics();
        refreshGateBoard();
    }
    if(editMode==='exit') {
        exitPoints.push(createGate(c,'exit'));
        calculateSafetyMetrics();
        refreshGateBoard();
    }    
    if(editMode==='bar-set') barricadePoints.push(c);
    if(editMode==='bar-rem') {
        const idx = barricadePoints.findIndex(b => Math.sqrt(Math.pow(b[0]-c[0],2)+Math.pow(b[1]-c[1],2)) < 0.0001);
        if(idx>=0) barricadePoints.splice(idx,1);
    }
    renderLayers();
});

animate();
/* close suggestions if clicked outside */
document.addEventListener("click", (e)=>{
    if(!searchInput.contains(e.target) && !suggestionBox.contains(e.target)){
        suggestionBox.style.display = "none";
    }
});

function updateClockDisplay(){

    const totalSec = Math.floor(simTimeSec);

    const hours = Math.floor(totalSec/3600);
    const minutes = Math.floor((totalSec%3600)/60);
    const seconds = totalSec%60;

    const hh = String(hours).padStart(2,'0');
    const mm = String(minutes).padStart(2,'0');
    const ss = String(seconds).padStart(2,'0');

    const clock = document.getElementById("event-clock");
    if(clock) clock.innerText = `${hh}:${mm}:${ss}`;

    // real world reference
    const realMin = Math.floor(simTimeSec/TIME_SCALE/60);
    const real = document.getElementById("real-clock");
    if(real) real.innerText = `~${realMin} real minutes`;
}
function updatePhaseLabel(){

    const phase = document.getElementById("phase-label");
    if(!phase) return;

    const arrivalEnd = arrivalDurationMin*60;
    const eventEnd = (arrivalDurationMin+eventDurationMin)*60;

    if(simTimeSec < arrivalEnd){
        phase.innerText = "Phase: Arrival (People entering)";
    }
    else if(simTimeSec < eventEnd){
        phase.innerText = "Phase: Event Running";
    }
    else{
        phase.innerText = "Phase: Exit Dispersal";
        eventEnded = true;
    }
}

const ML_SERVER_URL = 'http://localhost:5000/ingest';

async function sendToML() {

    if (typeof agents === 'undefined' || !agents || agents.length === 0) return;
    if (typeof isRunning !== 'undefined' && isRunning === false) return;

   // Count all agents inside target area as one venue-level zone
    const venueAgents = agents.filter(a =>
        polygonBounds &&
        a.pos[0] >= polygonBounds.minX && a.pos[0] <= polygonBounds.maxX &&
        a.pos[1] >= polygonBounds.minY && a.pos[1] <= polygonBounds.maxY
    );

    // Calculate target area size in m² (approximate)
    const latMeters = polygonBounds ? (polygonBounds.maxY - polygonBounds.minY) * 111000 : 0;
    const lngMeters = polygonBounds ? (polygonBounds.maxX - polygonBounds.minX) * 111000 : 0;
    const venueAreaM2 = latMeters * lngMeters;

   const payload = {
        agents: agents.map(a => ({
            pos: a.pos,
            vel: a.vel || a.velocity || [0,0], 
            zoneId: a.currentZone,
            state: a.state  
        })),
        // Venue-level aggregate — entire target area as one unit
        venue: {
            agentCount: venueAgents.length,
            areaM2: venueAreaM2,
            attendingCount: venueAgents.filter(a => a.state === 'attending').length,
            egressCount: venueAgents.filter(a => a.state === 'egress').length
        },
        // Simulation clock time — e.g. "00:05:32"
        simTime: document.getElementById('event-clock').innerText || '00:00:00',
        barricades: barricadePoints.map(b => ({ pos: b })),
        gates: [...entryPoints, ...exitPoints].map(g => ({
            id: g.id,
            type: g.type,
            pos: g.pos,
            open: g.open
        }))
    };

   
    try {
        await fetch(ML_SERVER_URL, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
    } catch (e) {
        console.warn("ML Server waiting...");
    }
}

setInterval(() => {
    sendToML();
}, 1000);

console.log("ML Module Loaded. Ready to sync.");
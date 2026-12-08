# EEG-ADK Analysis Studio (Frontend)

This is the Next.js/React frontend application for the EEG-ADK Multi-Agent System. It provides a real-time, dark-themed interactive dashboard allowing researchers to run analysis, review plans, and monitor EEG visualizations.

---

## Key Features

1. **Interactive File Browser**: Browse raw EEG recordings and BIDS directories dynamically inside the mounted `./data` host folder.
2. **Analysis Setup Studio**: Assign an optional custom **Run Name**, enter an analysis directive (or drop a `.txt`/`.md` file), and select a previous run via the **searchable Reference Run** picker.
3. **Real-time Event Streaming**: Powered by WebSockets with atomic `event_log` replay, monotonic `seq` deduplication, live Critic phase transitions, and bounded automatic reconnection.
4. **Interactive Plan Review Card**: A custom Human-in-the-Loop review component supporting **Approve**, **Edit** → **Request Plan Revision** (with feedback), and **Reject** actions.
5. **State Hydration & Run Management**: Queries the FastAPI backend to reload state, chat history, and plots when revisiting active or past runs; supports inline renaming, sidebar search, and permanent run deletion (with optional `ADMIN_API_KEY` confirmation).
6. **Central Tabbed Workspace**: Organizes each session into **Summary** (default initial view for finished runs, showing the auto-generated short summary), **Chat & Planning**, **Code Execution**, **Generated Plots**, and **Final Report** (rendering LaTeX math, inline plot images, primary results first, and a collapsed **Detailed Audit & Provenance** section below).

---

## Technical Stack

* **Framework**: React / Next.js 16 (App Router)
* **Language**: TypeScript
* **State Management & UI Core**: `assistant-ui` (ExternalStoreRuntime) for chat logic
* **Styling**: TailwindCSS & CSS Modules
* **Build Targets**: Configured in `standalone` output mode in `next.config.ts` for optimized Docker image sizes (~150MB).

---

## Developer Guide

### 1. Requirements
* Node.js v20.9.0 or higher
* npm v10 or higher

### 2. Optional: Override Local API Endpoint
By default, the browser client automatically targets `${window.location.protocol}//${window.location.hostname}:8000` (so both `localhost` and LAN/remote hosts work without rebuilding). To pin a custom backend URL explicitly, create `ui/.env.local`:
```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

### 3. Start Development Server
Install dependencies and boot Next.js in development mode:
```bash
npm install
npm run dev
```
Open [http://localhost:3000](http://localhost:3000) to view the application.

### 4. Build and Production Run
To build the optimized production package:
```bash
npm run build
npm run start
```

---

## Docker Production Integration

The application is built inside a multi-stage Docker container using [ui/Dockerfile](./Dockerfile):
* **Build Arg**: Optional `NEXT_PUBLIC_API_URL` build argument (empty by default so browser runtime hostname detection works for localhost and LAN deployments).
* **Size Optimization**: Only packages the standalone Node build, discarding `devDependencies` and temporary builder layers.
* **To run via Compose**:
  ```bash
  docker compose -f docker/docker-compose.yml up -d frontend
  ```

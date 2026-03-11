# Frontend — Next.js dashboard

## Local dev

```bash
cp .env.example .env.local
npm install
npm run dev
```

Runs at http://localhost:3000, expecting the API at `NEXT_PUBLIC_API_URL`
(defaults to http://localhost:8000).

## Structure

```
app/            App Router pages (login, register, dashboard, products, forecasts, simulation)
components/ui/  shadcn-style primitives (button, card, badge, input, label) — copied source, not a package
components/     chart + layout components
lib/            API client, shared types, cn() helper
```

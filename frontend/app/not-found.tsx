import { LinkButton } from "@/components/ui/button";

export default function NotFound() {
  return (
    <main className="flex min-h-screen flex-col items-center justify-center gap-4 p-4 text-center">
      <h1 className="text-2xl font-bold">Page not found</h1>
      <LinkButton href="/dashboard">Go to the dashboard</LinkButton>
    </main>
  );
}

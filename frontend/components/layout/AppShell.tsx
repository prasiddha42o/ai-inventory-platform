"use client";

import { useEffect, useSyncExternalStore } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { LayoutDashboard, Package, LineChart, SlidersHorizontal, LogOut } from "lucide-react";
import { cn } from "@/lib/utils";
import { isAuthenticated, logout } from "@/lib/api";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { href: "/products", label: "Products", icon: Package },
  { href: "/forecasts", label: "Forecasts", icon: LineChart },
  { href: "/simulation", label: "What-If Simulator", icon: SlidersHorizontal },
];

// also fires when another tab signs out
function subscribe(onChange: () => void) {
  window.addEventListener("storage", onChange);
  return () => window.removeEventListener("storage", onChange);
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  // null on the server, where there's no localStorage to look in
  const signedIn = useSyncExternalStore<boolean | null>(subscribe, isAuthenticated, () => null);

  useEffect(() => {
    // without this, every page fires calls that 401 and renders empty
    if (signedIn === false) router.replace("/login");
  }, [signedIn, router]);

  if (!signedIn) return null;

  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      <aside className="border-b border-border bg-card p-2 md:sticky md:top-0 md:flex md:h-screen md:w-64 md:shrink-0 md:flex-col md:border-b-0 md:border-r md:p-4">
        <div className="hidden px-2 text-lg font-bold md:mb-8 md:block">Inventory AI</div>
        <nav aria-label="Main" className="flex gap-1 overflow-x-auto md:flex-1 md:flex-col">
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
            const active = pathname === href || pathname?.startsWith(`${href}/`);
            return (
              <Link
                key={href}
                href={href}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "flex shrink-0 items-center gap-2 whitespace-nowrap rounded-md px-3 py-2 text-sm font-medium transition-colors md:gap-3",
                  active ? "bg-primary text-primary-foreground" : "hover:bg-muted",
                )}
              >
                <Icon className="hidden h-4 w-4 sm:block" aria-hidden />
                {label}
              </Link>
            );
          })}
          <button
            onClick={() => {
              logout();
              router.replace("/login");
            }}
            className="flex shrink-0 items-center gap-2 whitespace-nowrap rounded-md px-3 py-2 text-sm font-medium text-muted-foreground hover:bg-muted md:mt-auto md:gap-3"
          >
            <LogOut className="hidden h-4 w-4 sm:block" aria-hidden />
            Sign out
          </button>
        </nav>
      </aside>
      <main className="min-w-0 flex-1 p-4 md:p-8">{children}</main>
    </div>
  );
}

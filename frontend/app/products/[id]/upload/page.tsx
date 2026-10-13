"use client";

import { useState } from "react";
import { useParams } from "next/navigation";
import { AppShell } from "@/components/layout/AppShell";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button, LinkButton } from "@/components/ui/button";
import { ErrorMessage } from "@/components/ui/feedback";
import { Select } from "@/components/ui/select";
import { Badge } from "@/components/ui/badge";
import { api, errorMessage } from "@/lib/api";
import type { CsvCommitResponse, CsvPreviewResponse } from "@/lib/types";

export default function UploadCsvPage() {
  const params = useParams<{ id: string }>();
  const [preview, setPreview] = useState<CsvPreviewResponse | null>(null);
  const [manualMappings, setManualMappings] = useState<Record<string, string>>({});
  const [commitResult, setCommitResult] = useState<CsvCommitResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;

    setError(null);
    setCommitResult(null);
    setManualMappings({});
    setBusy(true);

    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await api.post<CsvPreviewResponse>("/api/v1/ingestion/preview", formData);
      setPreview(res);
    } catch (err) {
      setError(errorMessage(err, "Failed to preview file"));
      setPreview(null);
    } finally {
      setBusy(false);
      e.target.value = ""; // allow re-selecting the same file after a failed attempt
    }
  }

  async function handleCommit() {
    if (!preview) return;
    setError(null);
    setBusy(true);

    try {
      const res = await api.post<CsvCommitResponse>("/api/v1/ingestion/commit", {
        product_id: params.id,
        upload_token: preview.upload_token,
        manual_mappings: Object.entries(manualMappings).map(([canonical_field, source_column]) => ({
          canonical_field,
          source_column,
        })),
      });
      setCommitResult(res);
      setPreview(null);
    } catch (err) {
      setError(errorMessage(err, "Failed to commit rows"));
    } finally {
      setBusy(false);
    }
  }

  const stillUnresolved = preview?.unresolved_required_fields.filter((f) => !manualMappings[f]) ?? [];

  return (
    <AppShell>
      <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <h1 className="text-2xl font-bold">Upload sales history (CSV)</h1>
        <LinkButton variant="outline" href={`/products/${params.id}`}>
          Back to product
        </LinkButton>
      </div>

      <Card className="mb-6">
        <CardHeader>
          <CardTitle>1. Choose a file</CardTitle>
          <CardDescription>
            Any daily sales CSV — column names don&apos;t need to match exactly, auto-mapping fuzzy-matches
            them. Anything below 85% confidence is ignored unless you choose its column. Up to 10 MB.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <input
            type="file"
            accept=".csv"
            aria-label="CSV file"
            onChange={handleFileChange}
            disabled={busy}
            className="text-sm file:mr-4 file:rounded-md file:border-0 file:bg-primary file:px-4 file:py-2 file:text-sm file:font-medium file:text-primary-foreground"
          />
          {error && (
            <div className="mt-3">
              <ErrorMessage message={error} />
            </div>
          )}
        </CardContent>
      </Card>

      {preview && (
        <>
          <Card className="mb-6">
            <CardHeader>
              <CardTitle>2. Column mapping</CardTitle>
              <CardDescription>{preview.headers.length} columns detected, {preview.sample_rows.length} sample rows shown</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-border text-left text-muted-foreground">
                      <th className="pb-2 font-medium">Field</th>
                      <th className="pb-2 font-medium">Matched column</th>
                      <th className="pb-2 font-medium">Confidence</th>
                      <th className="pb-2 font-medium">Fix</th>
                    </tr>
                  </thead>
                  <tbody>
                    {preview.mappings.map((m) => (
                      <tr key={m.canonical_field} className="border-b border-border last:border-0">
                        <td className="py-2.5 font-mono text-xs">{m.canonical_field}</td>
                        <td className="py-2.5">{manualMappings[m.canonical_field] || (m.needs_manual_review ? "—" : m.source_column)}</td>
                        <td className="py-2.5">
                          {m.needs_manual_review ? (
                            <Badge variant="warning">{Math.round(m.confidence * 100)}%</Badge>
                          ) : (
                            <Badge variant="optimal">{Math.round(m.confidence * 100)}%</Badge>
                          )}
                        </td>
                        <td className="py-2.5">
                          <Select
                              aria-label={`Column for ${m.canonical_field}`}
                              className="h-8 w-auto px-2 text-xs"
                              value={manualMappings[m.canonical_field] ?? ""}
                              onChange={(e) =>
                                setManualMappings(({ [m.canonical_field]: _, ...rest }) =>
                                  e.target.value ? { ...rest, [m.canonical_field]: e.target.value } : rest,
                                )
                              }
                            >
                              <option value="">{m.needs_manual_review ? "Not mapped" : "Automatic"}</option>
                              {preview.headers.map((h) => (
                                <option key={h} value={h}>
                                  {h}
                                </option>
                              ))}
                          </Select>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {stillUnresolved.length > 0 && (
                <p className="mt-3 text-sm text-warning">
                  Map required field(s) before committing: {stillUnresolved.join(", ")}
                </p>
              )}
            </CardContent>
          </Card>

          <Card className="mb-6">
            <CardHeader>
              <CardTitle>Preview rows</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-border text-left text-muted-foreground">
                      {preview.headers.map((h) => (
                        <th key={h} className="whitespace-nowrap pb-2 pr-4 font-medium">
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {preview.sample_rows.map((row, i) => (
                      <tr key={i} className="border-b border-border last:border-0">
                        {preview.headers.map((h) => (
                          <td key={h} className="whitespace-nowrap py-2 pr-4">
                            {String(row[h] ?? "")}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>

          <Button onClick={handleCommit} disabled={busy || stillUnresolved.length > 0}>
            {busy ? "Committing…" : "Commit rows"}
          </Button>
        </>
      )}

      {commitResult && (
        <Card className="mt-6">
          <CardHeader>
            <CardTitle>Result</CardTitle>
          </CardHeader>
          <CardContent className="flex flex-col gap-2 text-sm">
            <p>
              <span className="font-medium">{commitResult.rows_inserted}</span> of{" "}
              <span className="font-medium">{commitResult.rows_received}</span> rows inserted
              {commitResult.rows_rejected > 0 && (
                <span className="text-warning"> ({commitResult.rows_rejected} rejected)</span>
              )}
              .
            </p>
            {commitResult.rows_already_present > 0 && (
              <p className="text-muted-foreground">
                {commitResult.rows_already_present} row(s) left unchanged: those dates already have sales.
              </p>
            )}
            {commitResult.duplicates_removed > 0 && (
              <p className="text-muted-foreground">
                {commitResult.duplicates_removed} row(s) repeated a date in the file; the first was kept.
              </p>
            )}
            {[...commitResult.rejected_reasons, ...commitResult.warnings].map((reason, i) => (
              <p key={i} className="text-muted-foreground">
                {reason}
              </p>
            ))}
            <LinkButton variant="outline" className="mt-2 self-start" href={`/products/${params.id}`}>
              Back to product
            </LinkButton>
          </CardContent>
        </Card>
      )}
    </AppShell>
  );
}

import { useEffect, useState, type Dispatch, type SetStateAction } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { ArrowLeft, Save, Search, XCircle } from "lucide-react";
import { Badge, Button, Panel, StatusBadge, useToast } from "../../components/ui";
import { formatDate } from "../../lib/utils";
import { extractErrorMessage, submissionService, type BackendOCRDocumentResult, type BackendOCRProcessingStatus } from "../../services/api";
import type { Submission } from "../../types/models";

export function OCRReviewPage({
  submissions: rows,
  setSubmissions,
}: {
  submissions: Submission[];
  setSubmissions?: Dispatch<SetStateAction<Submission[]>>;
}) {
  const { submissionId } = useParams();
  const navigate = useNavigate();
  const toast = useToast();
  const submission = rows.find((item) => item.id === submissionId);
  const [document, setDocument] = useState<BackendOCRDocumentResult | null>(null);
  const [processing, setProcessing] = useState<BackendOCRProcessingStatus | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [blockDrafts, setBlockDrafts] = useState<Record<string, string>>({});
  const [pageDrafts, setPageDrafts] = useState<Record<string, string>>({});
  const [saving, setSaving] = useState(false);
  const [cancelling, setCancelling] = useState(false);

  const hydrateDrafts = (doc: BackendOCRDocumentResult) => {
    const blocks: Record<string, string> = {};
    const pages: Record<string, string> = {};
    for (const p of doc.pages) {
      pages[String(p.page_number)] = p.full_text ?? "";
      for (const b of p.text_blocks) {
        blocks[b.block_id] = b.text ?? "";
      }
    }
    setBlockDrafts(blocks);
    setPageDrafts(pages);
  };

  useEffect(() => {
    if (!submission) return;
    let active = true;
    setLoading(true);
    setError("");
    setDocument(null);
    setProcessing(null);
    submissionService
      .getOcrResult(submission.id)
      .then((result) => {
        if (!active) return;
        if ("pages" in result) {
          setDocument(result);
          hydrateDrafts(result);
        } else {
          setProcessing(result);
        }
      })
      .catch((reason: unknown) => {
        if (active) setError(extractErrorMessage(reason, "Could not load OCR results."));
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [retry, submission?.id]);

  const handleSaveCorrections = async () => {
    if (!submission || !document) return;
    const changedBlocks: Record<string, string> = {};
    const changedPages: Record<string, string> = {};
    for (const p of document.pages) {
      const pKey = String(p.page_number);
      if ((pageDrafts[pKey] ?? "") !== (p.full_text ?? "")) {
        changedPages[pKey] = pageDrafts[pKey] ?? "";
      }
      for (const b of p.text_blocks) {
        if ((blockDrafts[b.block_id] ?? "") !== (b.text ?? "")) {
          changedBlocks[b.block_id] = blockDrafts[b.block_id] ?? "";
        }
      }
    }
    setSaving(true);
    setError("");
    try {
      const updated = await submissionService.saveOcrCorrections(submission.id, {
        block_corrections: changedBlocks,
        page_texts: changedPages,
      });
      setDocument(updated);
      hydrateDrafts(updated);
      toast("Saved OCR text corrections. Future AI answer checks will use the updated text.");
    } catch (err) {
      setError(extractErrorMessage(err, "Could not save OCR corrections."));
    } finally {
      setSaving(false);
    }
  };

  const handleCancelOcr = async () => {
    if (!submission) return;
    setCancelling(true);
    try {
      await submissionService.cancelOcrJob(submission.id);
      setSubmissions?.((curr) =>
        curr.map((item) => (item.id === submission.id ? { ...item, state: "Under Review" } : item))
      );
      toast("OCR job cancelled.");
      setRetry((v) => v + 1);
    } catch (err) {
      setError(extractErrorMessage(err, "Could not cancel the OCR job."));
    } finally {
      setCancelling(false);
    }
  };

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">MULTIMODAL OCR PIPELINE</div>
          <h1>OCR Extraction Review</h1>
          <p className="page-subtitle">Review and correct extracted text, region confidence, page order, and warnings from the OCR service.</p>
        </div>
        <div className="heading-actions">
          <Button variant="secondary" onClick={() => navigate(`/app/grading/${submission?.id ?? ""}`)}>
            <ArrowLeft size={14} />
            {submission ? "Back to grading" : "Back to queue"}
          </Button>
          {submission && (
            <Button variant="secondary" disabled={loading || saving} onClick={() => setRetry((value) => value + 1)}>
              {loading ? "Refreshing…" : "Refresh OCR"}
            </Button>
          )}
          {submission && document && (
            <Button disabled={saving || loading} onClick={() => void handleSaveCorrections()}>
              <Save size={14} />
              {saving ? "Saving…" : "Save OCR Corrections"}
            </Button>
          )}
        </div>
      </div>

      {submission ? (
        <div style={{ display: "grid", gap: "16px" }}>
          {error && <p role="alert" className="answer-check-error">{error}</p>}
          {processing && (
            <Panel style={{ padding: "20px", display: "flex", justifyContent: "space-between", alignItems: "center", gap: "16px", flexWrap: "wrap" }}>
              <div>
                <h2>OCR processing</h2>
                <p>{processing.message}</p>
                <p>Stage: {processing.stage} · {processing.progress}%</p>
              </div>
              {["queued", "processing"].includes(processing.status) && (
                <Button variant="secondary" disabled={cancelling} onClick={() => void handleCancelOcr()}>
                  <XCircle size={14} />
                  {cancelling ? "Cancelling…" : "Cancel OCR Job"}
                </Button>
              )}
            </Panel>
          )}
          <Panel style={{ padding: "20px" }}>
            <div className="section-heading">
              <div>
                <h2>Submission Document Analysis</h2>
                <p>Submitted {formatDate(submission.submittedAt)} · File: {submission.fileName || "PDF submission"}</p>
              </div>
              <StatusBadge status={document?.status ?? submission.ocr.state} />
            </div>

            {document ? (
              <>
                <p>
                  Processed {document.processing_summary.processed_pages} of {document.processing_summary.total_pages} pages
                  {document.processing_summary.failed_pages > 0 &&
                    ` · ${document.processing_summary.failed_pages} failed`}
                </p>
                {document.warnings.map((warning, index) => <p role="status" key={`warning-${index}`}>{warning}</p>)}
                {document.errors.map((message, index) => <p role="alert" key={`error-${index}`}>{message}</p>)}
                {document.pages.map((page) => (
                  <section key={`${document.job_id}-${page.page_number}`} style={{ marginTop: "18px" }}>
                    <h3 style={{ fontSize: "14px" }}>Page {page.page_number} · {page.status}</h3>
                    {page.warnings.map((warning, index) => (
                      <p role="status" key={`page-${page.page_number}-${index}`}>{warning}</p>
                    ))}
                    <div className="field-block" style={{ marginBottom: "12px" }}>
                      <label htmlFor={`ocr-page-${page.page_number}`}>Page {page.page_number} transcript (editable)</label>
                      <textarea
                        id={`ocr-page-${page.page_number}`}
                        rows={5}
                        value={pageDrafts[String(page.page_number)] ?? page.full_text ?? ""}
                        onChange={(e) =>
                          setPageDrafts((curr) => ({ ...curr, [String(page.page_number)]: e.target.value }))
                        }
                        style={{ width: "100%", fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace", fontSize: "12px" }}
                      />
                    </div>
                    {page.text_blocks.map((block) => (
                      <div key={block.block_id} style={{ borderBottom: "1px solid #E7EBE3", padding: "10px 0" }}>
                        <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", marginBottom: "6px" }}>
                          <Badge tone="ink">Region {block.sequence} · {block.type}</Badge>
                          {block.confidence !== null && (
                            <Badge tone={block.confidence < 0.6 ? "gold" : "sage"}>
                              Confidence {Math.round(block.confidence * 100)}%
                            </Badge>
                          )}
                          <small>
                            Box ({block.bounding_box.x1}, {block.bounding_box.y1})–({block.bounding_box.x2},{" "}
                            {block.bounding_box.y2})
                          </small>
                        </div>
                        <textarea
                          rows={block.metadata?.content_type === "code" ? 5 : 2}
                          value={blockDrafts[block.block_id] ?? block.text ?? ""}
                          onChange={(e) =>
                            setBlockDrafts((curr) => ({ ...curr, [block.block_id]: e.target.value }))
                          }
                          style={{
                            width: "100%",
                            fontSize: "13px",
                            fontFamily: block.metadata?.content_type === "code"
                              ? "ui-monospace, SFMono-Regular, Menlo, monospace"
                              : undefined,
                          }}
                        />
                        {block.warnings.map((warning, index) => (
                          <p role="status" key={`${block.block_id}-${index}`}>{warning}</p>
                        ))}
                      </div>
                    ))}
                    {page.math_blocks.map((block, index) => (
                      <div key={`${page.page_number}-math-${index}`} style={{ padding: "8px 0" }}>
                        <p>Math region: {block.recognized_text || block.latex || "Unreadable"}</p>
                        {block.confidence !== null && <small>Confidence {Math.round(block.confidence * 100)}%</small>}
                        {block.requires_manual_review && <p role="status">Requires teacher review.</p>}
                      </div>
                    ))}
                  </section>
                ))}
                {!document.pages.length && <p>No page-level OCR output was returned.</p>}
              </>
            ) : !loading && !processing && !error ? (
              <div className="ocr-box">No OCR result is available yet. Use Refresh OCR to check again.</div>
            ) : null}
          </Panel>
        </div>
      ) : (
        <Panel className="empty-state" style={{ padding: "3rem", textAlign: "center", color: "#5C6E61" }}>
          <Search size={32} style={{ margin: "0 auto 12px", opacity: 0.6 }} />
          <h3>No submission selected for OCR review</h3>
          <p style={{ margin: "8px 0 16px" }}>
            Select a submission from the queue to inspect OCR results and confidence scores.
          </p>
          <Button variant="secondary" onClick={() => navigate("/app/submissions")}>
            View submissions queue
          </Button>
        </Panel>
      )}
    </>
  );
}

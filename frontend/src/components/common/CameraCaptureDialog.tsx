import { useEffect, useRef, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { AlertCircle, Camera, Check, RefreshCw, Upload, X } from "lucide-react";
import { Button } from "../ui";

/**
 * Reusable live-camera modal for capturing handwritten papers, syllabi, or notes.
 * Stops all media tracks on close/unmount and falls back to native `<input capture>`
 * when `navigator.mediaDevices.getUserMedia` is unavailable or denied.
 */
export function CameraCaptureDialog({
  open,
  onOpenChange,
  title = "Take photo",
  description = "Hold the page flat in good lighting, then capture a clear photo.",
  filenamePrefix = "camera-capture",
  onCapture,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title?: string;
  description?: string;
  filenamePrefix?: string;
  onCapture: (file: File) => void;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const fallbackInputRef = useRef<HTMLInputElement>(null);

  const [facingMode, setFacingMode] = useState<"environment" | "user">("environment");
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [capturedFile, setCapturedFile] = useState<File | null>(null);

  const stopStream = () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  };

  const clearPreview = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setCapturedFile(null);
  };

  useEffect(() => {
    if (!open) {
      stopStream();
      clearPreview();
      setError("");
      return;
    }
    if (capturedFile) return;

    let cancelled = false;
    setError("");
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setError("Live camera preview is not supported in this browser/context. Use device upload below.");
      return;
    }

    setStarting(true);
    navigator.mediaDevices
      .getUserMedia({
        video: { facingMode: { ideal: facingMode }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      })
      .then((stream) => {
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          void videoRef.current.play().catch(() => undefined);
        }
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        const msg = err instanceof Error ? err.message : "Could not access camera.";
        setError(`Camera unavailable (${msg}). Allow camera permission or pick an image file below.`);
      })
      .finally(() => {
        if (!cancelled) setStarting(false);
      });

    return () => {
      cancelled = true;
      stopStream();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, facingMode, capturedFile]);

  const snapPhoto = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || !video.videoWidth || !video.videoHeight) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        const file = new File([blob], `${filenamePrefix}-${Date.now()}.jpg`, { type: "image/jpeg" });
        stopStream();
        clearPreview();
        setCapturedFile(file);
        setPreviewUrl(URL.createObjectURL(blob));
      },
      "image/jpeg",
      0.92
    );
  };

  const confirmPhoto = () => {
    if (!capturedFile) return;
    const file = capturedFile;
    onOpenChange(false);
    onCapture(file);
  };

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="modal-backdrop" />
        <Dialog.Content className="modal" style={{ maxWidth: "560px" }} aria-describedby="camera-capture-desc">
          <div className="modal-head">
            <Dialog.Title className="modal-title">{title}</Dialog.Title>
            <Dialog.Close asChild>
              <Button variant="quiet" size="icon" aria-label="Close">
                <X size={15} />
              </Button>
            </Dialog.Close>
          </div>
          <Dialog.Description id="camera-capture-desc" className="modal-description">
            {description}
          </Dialog.Description>

          <canvas ref={canvasRef} style={{ display: "none" }} />
          <input
            ref={fallbackInputRef}
            type="file"
            accept="image/*"
            capture="environment"
            style={{ display: "none" }}
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              if (!file) return;
              onOpenChange(false);
              onCapture(file);
            }}
          />

          <div
            style={{
              borderRadius: "10px",
              overflow: "hidden",
              background: "#111915",
              minHeight: "260px",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              position: "relative",
              marginTop: "8px",
            }}
          >
            {previewUrl ? (
              <img
                src={previewUrl}
                alt="Captured page preview"
                style={{ width: "100%", maxHeight: "360px", objectFit: "contain", display: "block" }}
              />
            ) : error ? (
              <div style={{ padding: "24px", textAlign: "center", color: "#E7EBE3", fontSize: "13px" }}>
                <AlertCircle size={22} style={{ marginBottom: "8px", color: "#E8C547" }} />
                <p style={{ margin: "0 0 12px" }}>{error}</p>
                <Button variant="secondary" size="sm" onClick={() => fallbackInputRef.current?.click()}>
                  <Upload size={13} />
                  Take / Choose photo from device
                </Button>
              </div>
            ) : (
              <>
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  style={{ width: "100%", maxHeight: "360px", objectFit: "contain", display: "block" }}
                />
                {starting && (
                  <div style={{ position: "absolute", color: "#E7EBE3", fontSize: "12px" }}>
                    <span className="button-spinner" /> Starting camera…
                  </div>
                )}
              </>
            )}
          </div>

          <div className="modal-actions" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: "8px" }}>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={() => fallbackInputRef.current?.click()}
            >
              <Upload size={13} />
              Device camera / file
            </Button>

            <div style={{ display: "flex", gap: "8px" }}>
              {previewUrl ? (
                <>
                  <Button type="button" variant="secondary" onClick={clearPreview}>
                    <RefreshCw size={13} />
                    Retake
                  </Button>
                  <Button type="button" onClick={confirmPhoto}>
                    <Check size={14} />
                    Use photo
                  </Button>
                </>
              ) : (
                <>
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    disabled={Boolean(error) || starting}
                    onClick={() => setFacingMode((m) => (m === "environment" ? "user" : "environment"))}
                  >
                    <RefreshCw size={13} />
                    Flip camera
                  </Button>
                  <Button type="button" disabled={Boolean(error) || starting} onClick={snapPhoto}>
                    <Camera size={14} />
                    Capture photo
                  </Button>
                </>
              )}
            </div>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

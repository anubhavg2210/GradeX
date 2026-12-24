import { useEffect, useState, type FormEvent } from "react";
import { useAppState } from "../../App";
import { Badge, Button, Panel, useToast } from "../../components/ui";
import { extractErrorMessage } from "../../services/api";
import { updateDisplayName } from "../../services/auth";

export function SettingsPage() {
  const { user, refreshSession } = useAppState();
  const toast = useToast();
  const [name, setName] = useState(user?.name ?? "");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    setName(user?.name ?? "");
  }, [user?.name]);

  const trimmed = name.trim();
  const dirty = Boolean(user && trimmed && trimmed !== user.name);

  const saveProfile = async (event: FormEvent) => {
    event.preventDefault();
    if (!trimmed) {
      toast("Display name cannot be empty.", "info");
      return;
    }
    setSaving(true);
    try {
      await updateDisplayName(trimmed);
      await refreshSession();
      toast("Profile updated.", "success");
    } catch (error) {
      toast(extractErrorMessage(error, "Could not update profile name."), "info");
    } finally {
      setSaving(false);
    }
  };

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">PREFERENCES & PROFILE</div>
          <h1>Settings</h1>
          <p className="page-subtitle">Your trusted account profile and academic workspace configuration.</p>
        </div>
      </div>
      <Panel className="editor-card" style={{ maxWidth: "600px" }}>
        <div className="section-heading">
          <div>
            <h2>Account Profile</h2>
            <p>Verified authentication details</p>
          </div>
          <Badge tone="sage">{user?.role === "teacher" ? "Faculty" : "Student"}</Badge>
        </div>
        <form onSubmit={saveProfile}>
          <div className="field-block">
            <label htmlFor="settings-display-name">Full Name</label>
            <div style={{ display: "flex", gap: "10px", alignItems: "center" }}>
              <input
                id="settings-display-name"
                className="field-input"
                value={name}
                maxLength={120}
                onChange={(e) => setName(e.target.value)}
                required
              />
              <Button type="submit" size="sm" disabled={saving || !dirty}>
                {saving ? "Saving…" : "Save"}
              </Button>
            </div>
          </div>
          <div className="field-block">
            <label>Email address</label>
            <input className="field-input" value={user?.email ?? ""} readOnly />
          </div>
          <div className="field-block">
            <label>User Identifier</label>
            <input className="field-input" value={user?.id ?? ""} readOnly />
          </div>
          <div className="field-block">
            <label>Account Role</label>
            <input className="field-input" value={user?.role ?? ""} readOnly />
          </div>
        </form>
      </Panel>
    </>
  );
}


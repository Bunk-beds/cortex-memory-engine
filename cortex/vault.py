"""
Vault Manager for Cortex.
Handles human-readable Markdown notes, YAML frontmatter serialization, and wikilink parsing.
"""

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml
except ImportError:
    yaml = None


def parse_frontmatter(content: str) -> Tuple[Dict[str, Any], str]:
    """Extract YAML frontmatter and markdown body from file content."""
    if not content.startswith("---"):
        return {}, content

    parts = content.split("---", 2)
    if len(parts) < 3:
        return {}, content

    raw_yaml = parts[1].strip()
    body = parts[2].strip()

    metadata = {}
    if yaml:
        try:
            metadata = yaml.safe_load(raw_yaml) or {}
        except Exception:
            metadata = {}
    else:
        # Fallback simple key-value parser
        for line in raw_yaml.splitlines():
            line = line.strip()
            if ":" in line and not line.startswith("#"):
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip()
                # Check for list syntax [item1, item2]
                if v.startswith("[") and v.endswith("]"):
                    items = [x.strip().strip("'\"") for x in v[1:-1].split(",") if x.strip()]
                    metadata[k] = items
                elif v.lower() in ("true", "yes"):
                    metadata[k] = True
                elif v.lower() in ("false", "no"):
                    metadata[k] = False
                else:
                    metadata[k] = v.strip("'\"")

    if not isinstance(metadata, dict):
        metadata = {}

    return metadata, body


def serialize_frontmatter(metadata: Dict[str, Any], body: str) -> str:
    """Combine metadata dict and markdown body into valid Markdown with YAML frontmatter."""
    if yaml:
        yaml_str = yaml.dump(metadata, sort_keys=False, allow_unicode=True).strip()
    else:
        lines = []
        for k, v in metadata.items():
            if isinstance(v, list):
                lines.append(f"{k}: [{', '.join(str(x) for x in v)}]")
            else:
                lines.append(f"{k}: {v}")
        yaml_str = "\n".join(lines)

    return f"---\n{yaml_str}\n---\n\n{body}\n"


def slugify(text: str) -> str:
    """Generate a clean, filesystem-safe filename slug."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "-", text)
    return text[:80].strip("-") or "note"


class VaultNote:
    def __init__(
        self,
        id: str,
        rel_path: str,
        title: str,
        note_type: str,
        metadata: Dict[str, Any],
        body: str,
        mtime: float,
    ):
        self.id = id
        self.rel_path = rel_path
        self.title = title
        self.note_type = note_type
        self.metadata = metadata
        self.body = body
        self.mtime = mtime

    @property
    def tags(self) -> List[str]:
        raw = self.metadata.get("tags", [])
        if isinstance(raw, list):
            return [str(t) for t in raw]
        elif isinstance(raw, str):
            return [t.strip() for t in raw.split(",") if t.strip()]
        return []

    @property
    def error_signature(self) -> str:
        # Look for ### 🚨 Error Signature or similar in body
        match = re.search(r"###\s*🚨?\s*Error Signature\s*```(?:\w+)?\n([\s\S]*?)```", self.body, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        # Fallback to metadata
        return str(self.metadata.get("error_signature", ""))

    @property
    def summary(self) -> str:
        # Look for explicit description in metadata
        desc = self.metadata.get("description") or self.metadata.get("summary")
        if desc:
            return str(desc).strip()
        # Look for Root Cause
        rc_match = re.search(r"###\s*🔍?\s*Root Cause\s*\n+([\s\S]*?)(?=\n###|\Z)", self.body, re.IGNORECASE)
        if rc_match:
            lines = [l.strip() for l in rc_match.group(1).splitlines() if l.strip()]
            if lines:
                return lines[0][:200]
        # First non-header paragraph
        paragraphs = [p.strip() for p in self.body.split("\n\n") if p.strip() and not p.strip().startswith("#")]
        if paragraphs:
            return paragraphs[0].replace("\n", " ")[:200]
        return self.title

    @property
    def wikilinks(self) -> List[str]:
        return re.findall(r"\[\[(.*?)\]\]", self.body)

    @property
    def status(self) -> str:
        return str(self.metadata.get("status", "active")).lower()

    @property
    def superseded_by(self) -> Optional[str]:
        val = self.metadata.get("superseded_by")
        return str(val) if val else None

    @property
    def supersedes(self) -> List[str]:
        raw = self.metadata.get("supersedes", [])
        if isinstance(raw, list):
            return [str(s) for s in raw]
        elif isinstance(raw, str):
            return [s.strip() for s in raw.split(",") if s.strip()]
        return []


class VaultManager:
    VALID_TYPES = {
        "troubleshooting",
        "architecture",
        "decision",
        "blueprint",
        "hardware",
        "fact",
        "rule",
        "general",
    }

    def __init__(self, vault_path: Path):
        self.vault_path = Path(vault_path)
        self.vault_path.mkdir(parents=True, exist_ok=True)
        for t in self.VALID_TYPES:
            (self.vault_path / t).mkdir(parents=True, exist_ok=True)

    def load_note_file(self, full_path: Path) -> Optional[VaultNote]:
        try:
            if not full_path.is_file() or not full_path.name.endswith(".md"):
                return None
            rel_path = str(full_path.relative_to(self.vault_path))
            content = full_path.read_text(encoding="utf-8")
            mtime = full_path.stat().st_mtime
            metadata, body = parse_frontmatter(content)

            # Determine title
            title = metadata.get("title")
            if not title:
                # First H1
                h1_match = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
                title = h1_match.group(1).strip() if h1_match else full_path.stem

            # Determine note type from folder or metadata
            folder_type = rel_path.split(os.sep)[0] if os.sep in rel_path else "general"
            note_type = metadata.get("type", folder_type)
            if note_type not in self.VALID_TYPES:
                note_type = "general"

            note_id = str(metadata.get("id") or slugify(title))

            return VaultNote(
                id=note_id,
                rel_path=rel_path,
                title=title,
                note_type=note_type,
                metadata=metadata,
                body=body,
                mtime=mtime,
            )
        except Exception:
            return None

    def list_all_notes(self) -> List[VaultNote]:
        notes = []
        for p in self.vault_path.rglob("*.md"):
            if p.name.startswith("."):
                continue
            note = self.load_note_file(p)
            if note:
                notes.append(note)
        return notes

    def read_note(self, target: str) -> Optional[VaultNote]:
        """Read a note by relative path, full path, or ID/title slug."""
        clean = target.strip().lstrip("/")
        # Try direct relative path
        direct = self.vault_path / clean
        if direct.is_file():
            return self.load_note_file(direct)
        if not clean.endswith(".md"):
            with_md = self.vault_path / f"{clean}.md"
            if with_md.is_file():
                return self.load_note_file(with_md)

        # Search across all notes by ID or slug match
        target_slug = slugify(clean)
        for note in self.list_all_notes():
            if note.id == clean or slugify(note.id) == target_slug or slugify(note.title) == target_slug:
                return note
        return None

    def store_note(
        self,
        title: str,
        content: str,
        note_type: str = "general",
        tags: Optional[List[str]] = None,
        error_signature: Optional[str] = None,
        root_cause: Optional[str] = None,
        solution: Optional[str] = None,
        affected_systems: Optional[List[str]] = None,
        related_wikilinks: Optional[List[str]] = None,
        custom_id: Optional[str] = None,
    ) -> VaultNote:
        """Create or update a structured Markdown note in the vault."""
        if note_type not in self.VALID_TYPES:
            note_type = "general"

        now_iso = datetime.now(timezone.utc).isoformat()
        slug = slugify(title)
        note_id = custom_id or slug

        type_dir = self.vault_path / note_type
        type_dir.mkdir(parents=True, exist_ok=True)
        file_path = type_dir / f"{slug}.md"

        metadata: Dict[str, Any] = {
            "id": note_id,
            "title": title,
            "type": note_type,
            "tags": tags or [],
            "created_at": now_iso,
            "updated_at": now_iso,
            "status": "active",
            "confidence": "high",
        }
        if affected_systems:
            metadata["affected_systems"] = affected_systems

        # If it's a troubleshooting note and structured fields were provided, format neatly
        body_parts = []
        body_parts.append(f"# {title}\n")

        if content and content.strip():
            body_parts.append(content.strip() + "\n")

        if error_signature:
            body_parts.append(f"### 🚨 Error Signature\n```text\n{error_signature.strip()}\n```\n")
        if root_cause:
            body_parts.append(f"### 🔍 Root Cause\n{root_cause.strip()}\n")
        if solution:
            body_parts.append(f"### ✅ Verified Solution\n```bash\n{solution.strip()}\n```\n")

        if related_wikilinks:
            links_formatted = "\n".join(f"- [[{link.strip()}]]" for link in related_wikilinks if link.strip())
            body_parts.append(f"### 🔗 Related Knowledge & Synapses\n{links_formatted}\n")

        full_body = "\n".join(body_parts)
        full_content = serialize_frontmatter(metadata, full_body)

        file_path.write_text(full_content, encoding="utf-8")
        return self.load_note_file(file_path)

    def supersede_note(
        self,
        old_target: str,
        new_target: str,
        reason: Optional[str] = None,
    ) -> Tuple[Optional[VaultNote], Optional[VaultNote]]:
        """
        Mark old_target as superseded by new_target and establish temporal lineage links.
        """
        old_note = self.read_note(old_target)
        new_note = self.read_note(new_target)
        if not old_note or not new_note:
            return None, None

        now_iso = datetime.now(timezone.utc).isoformat()
        now_date = now_iso.split("T")[0]

        # 1. Update old note
        old_meta = dict(old_note.metadata)
        old_meta["status"] = "superseded"
        old_meta["superseded_by"] = new_note.id
        old_meta["superseded_date"] = now_iso
        if reason:
            old_meta["superseded_reason"] = reason

        # Insert prominent warning callout banner in old note body
        warning_banner = f"> [!WARNING]\n> **SUPERSEDED**: This solution was superseded on {now_date} by [[{new_note.title}]].\n"
        if reason:
            warning_banner += f"> **Reason**: {reason.strip()}\n"

        old_body = old_note.body
        if "> [!WARNING]\n> **SUPERSEDED**" in old_body:
            old_body = re.sub(
                r">\s*\[!WARNING\]\s*\n> \*\*SUPERSEDED\*\*[\s\S]*?(?=\n\n|\n#|\Z)",
                warning_banner.strip(),
                old_body,
            )
        else:
            h1_match = re.search(r"^(#\s+[^\n]+\n+)", old_body)
            if h1_match:
                prefix = h1_match.group(1)
                rest = old_body[len(prefix):]
                old_body = f"{prefix}{warning_banner}\n{rest}"
            else:
                old_body = f"{warning_banner}\n\n{old_body}"

        old_file = self.vault_path / old_note.rel_path
        old_file.write_text(serialize_frontmatter(old_meta, old_body), encoding="utf-8")
        updated_old = self.load_note_file(old_file)

        # 2. Update new note
        new_meta = dict(new_note.metadata)
        supersedes_list = new_meta.get("supersedes", [])
        if isinstance(supersedes_list, str):
            supersedes_list = [supersedes_list]
        elif not isinstance(supersedes_list, list):
            supersedes_list = []
        if old_note.id not in supersedes_list:
            supersedes_list.append(old_note.id)
        new_meta["supersedes"] = supersedes_list

        new_file = self.vault_path / new_note.rel_path
        new_file.write_text(serialize_frontmatter(new_meta, new_note.body), encoding="utf-8")
        updated_new = self.load_note_file(new_file)

        return updated_old, updated_new

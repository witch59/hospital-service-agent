import { randomBytes } from "node:crypto";
import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { DatabaseSync } from "node:sqlite";

type TicketStatus = "pending" | "in_progress" | "resolved";

export type Ticket = {
  id: string;
  description: string;
  status: TicketStatus;
  assignee: string | null;
  resolution: string | null;
  createdAt: string;
  updatedAt: string;
};

const columns = `id, description, status, assignee, resolution,
  created_at AS createdAt, updated_at AS updatedAt`;

export class TicketStore {
  private readonly db: DatabaseSync;

  constructor(path: string) {
    mkdirSync(dirname(path), { recursive: true });
    this.db = new DatabaseSync(path);
    this.db.exec(`
      PRAGMA busy_timeout = 5000;
      CREATE TABLE IF NOT EXISTS tickets (
        id TEXT PRIMARY KEY,
        idempotency_key TEXT NOT NULL UNIQUE,
        description TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'in_progress', 'resolved')),
        assignee TEXT,
        resolution TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
      ) STRICT;
    `);
  }

  close() {
    this.db.close();
  }

  create(key: string, description: string) {
    const id = `HD-${randomBytes(16).toString("hex").toUpperCase()}`;
    const time = new Date().toISOString();
    const inserted = this.db.prepare(`
      INSERT INTO tickets (id, idempotency_key, description, created_at, updated_at)
      VALUES (?, ?, ?, ?, ?)
      ON CONFLICT (idempotency_key) DO NOTHING
      RETURNING ${columns}
    `).get(id, key, description, time, time) as Ticket | undefined;
    if (inserted) return { ticket: inserted, created: true };

    const existing = this.db.prepare(`SELECT ${columns} FROM tickets WHERE idempotency_key = ?`).get(key) as Ticket;
    return { ticket: existing, created: false };
  }

  find(id: string) {
    return this.db.prepare(`SELECT ${columns} FROM tickets WHERE id = ?`).get(id) as Ticket | undefined;
  }

  list() {
    return this.db.prepare(`
      SELECT ${columns} FROM tickets
      ORDER BY CASE status WHEN 'pending' THEN 0 WHEN 'in_progress' THEN 1 ELSE 2 END, updated_at DESC, id
    `).all() as Ticket[];
  }

  claim(id: string, assignee: string) {
    return this.db.prepare(`
      UPDATE tickets SET status = 'in_progress', assignee = ?, updated_at = ?
      WHERE id = ? AND status = 'pending' RETURNING ${columns}
    `).get(assignee, new Date().toISOString(), id) as Ticket | undefined;
  }

  resolve(id: string, resolution: string) {
    return this.db.prepare(`
      UPDATE tickets SET status = 'resolved', resolution = ?, updated_at = ?
      WHERE id = ? AND status = 'in_progress' RETURNING ${columns}
    `).get(resolution, new Date().toISOString(), id) as Ticket | undefined;
  }
}

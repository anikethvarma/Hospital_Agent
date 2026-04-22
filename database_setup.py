from pathlib import Path
import sqlite3

DB_PATH = Path(__file__).with_name("database.db")


def ensure_column(cursor: sqlite3.Cursor, table_name: str, column_name: str, column_type: str) -> None:
    existing_columns = {
        row[1]
        for row in cursor.execute(f"PRAGMA table_info({table_name})").fetchall()
    }
    if column_name not in existing_columns:
        cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")


def setup_database() -> None:
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    # ── patient_logs (legacy, kept for backward compat) ──────────────────────
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS patient_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            symptom TEXT,
            severity TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    ensure_column(cursor, "patient_logs", "trend", "TEXT")
    ensure_column(cursor, "patient_logs", "risk", "TEXT")
    ensure_column(cursor, "patient_logs", "operation", "TEXT")
    ensure_column(cursor, "patient_logs", "precautions", "TEXT")
    ensure_column(cursor, "patient_logs", "response", "TEXT")

    # ── physicians ────────────────────────────────────────────────────────────
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS physicians (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            specialty TEXT,
            location TEXT,
            rating REAL,
            available INTEGER
        )
        """
    )
    ensure_column(cursor, "physicians", "designation", "TEXT DEFAULT 'consultant'")
    ensure_column(cursor, "physicians", "department", "TEXT")
    ensure_column(cursor, "physicians", "supervisor_id", "INTEGER")

    # ── doctor_schedules ──────────────────────────────────────────────────────
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS doctor_schedules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doctor_id INTEGER NOT NULL,
            day_of_week INTEGER NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL,
            slot_duration_minutes INTEGER NOT NULL DEFAULT 30,
            FOREIGN KEY (doctor_id) REFERENCES physicians(id)
        )
        """
    )

    # ── patients ──────────────────────────────────────────────────────────────
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            primary_doctor_id INTEGER NOT NULL,
            FOREIGN KEY (primary_doctor_id) REFERENCES physicians(id)
        )
        """
    )

    # ── surgeries ─────────────────────────────────────────────────────────────
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS surgeries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            surgery_name TEXT NOT NULL,
            surgery_date TEXT NOT NULL,
            notes TEXT,
            FOREIGN KEY (patient_id) REFERENCES patients(id)
        )
        """
    )

    # ── medications ───────────────────────────────────────────────────────────
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS medications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            medication_name TEXT NOT NULL,
            dosage TEXT NOT NULL,
            frequency TEXT NOT NULL,
            usage_status TEXT NOT NULL CHECK(usage_status IN ('active', 'paused', 'discontinued')),
            notes TEXT,
            FOREIGN KEY (patient_id) REFERENCES patients(id)
        )
        """
    )

    # ── appointments ──────────────────────────────────────────────────────────
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='appointments'")
    appointments_exists = cursor.fetchone() is not None

    if appointments_exists:
        existing_columns = {
            row[1]
            for row in cursor.execute("PRAGMA table_info(appointments)").fetchall()
        }
        needs_migration = "patient_id" not in existing_columns or "kind" not in existing_columns
        if needs_migration:
            cursor.execute("ALTER TABLE appointments RENAME TO appointments_old")
            cursor.execute(
                """
                CREATE TABLE appointments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_name TEXT,
                    patient_id INTEGER,
                    doctor_id INTEGER,
                    time TEXT,
                    scheduled_for TEXT,
                    status TEXT CHECK(status IN ('booked', 'completed', 'cancelled')),
                    kind TEXT CHECK(kind IN ('urgent', 'routine', 'follow-up')),
                    FOREIGN KEY (patient_id) REFERENCES patients(id),
                    FOREIGN KEY (doctor_id) REFERENCES physicians(id)
                )
                """
            )
            cursor.execute(
                """
                INSERT INTO appointments (id, patient_name, doctor_id, time, status)
                SELECT id, patient_name, doctor_id, time, status FROM appointments_old
                """
            )
            cursor.execute("DROP TABLE appointments_old")
    else:
        cursor.execute(
            """
            CREATE TABLE appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_name TEXT,
                patient_id INTEGER,
                doctor_id INTEGER,
                time TEXT,
                scheduled_for TEXT,
                status TEXT CHECK(status IN ('booked', 'completed', 'cancelled')),
                kind TEXT CHECK(kind IN ('urgent', 'routine', 'follow-up')),
                FOREIGN KEY (patient_id) REFERENCES patients(id),
                FOREIGN KEY (doctor_id) REFERENCES physicians(id)
            )
            """
        )

    # ── patient_interactions ──────────────────────────────────────────────────
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS patient_interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            patient_message TEXT NOT NULL,
            extracted_symptom TEXT NOT NULL,
            severity TEXT NOT NULL CHECK(severity IN ('low', 'medium', 'high')),
            risk TEXT NOT NULL,
            decision TEXT NOT NULL CHECK(decision IN ('info', 'urgent_appointment')),
            agent_response TEXT NOT NULL,
            memory_snapshot TEXT NOT NULL,
            appointment_id INTEGER,
            review_status TEXT NOT NULL DEFAULT 'new' CHECK(review_status IN ('new', 'reviewed')),
            reviewed_at TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients(id),
            FOREIGN KEY (appointment_id) REFERENCES appointments(id)
        )
        """
    )

    # ── Seed physicians (seniors + juniors) ───────────────────────────────────
    physician_count = cursor.execute("SELECT COUNT(*) FROM physicians").fetchone()[0]
    if physician_count == 0:
        cursor.executemany(
            """
            INSERT INTO physicians (name, specialty, location, rating, available, designation, department, supervisor_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                # Senior consultants
                ("Dr. Priya Mehta",   "Cardiologist",      "City Hospital",        4.9, 1, "senior_consultant", "Cardiology",   None),
                ("Dr. Arjun Rao",     "Orthopedic",        "Ortho Care Center",    4.7, 1, "senior_consultant", "Orthopedics",  None),
                ("Dr. Neha Sharma",   "General Physician", "Family Health Clinic", 4.8, 1, "senior_consultant", "General",      None),
                # Junior doctors (supervisor_id filled below after insert)
                ("Dr. Rohan Kapoor",  "Cardiologist",      "City Hospital",        4.3, 1, "junior_doctor",     "Cardiology",   None),
                ("Dr. Ananya Iyer",   "Orthopedic",        "Ortho Care Center",    4.2, 1, "junior_doctor",     "Orthopedics",  None),
                ("Dr. Suresh Nair",   "General Physician", "Family Health Clinic", 4.1, 1, "resident",          "General",      None),
            ],
        )
        # Set supervisor_id for junior doctors
        ids = [row[0] for row in cursor.execute("SELECT id FROM physicians ORDER BY id").fetchall()]
        # ids[0]=Priya, ids[1]=Arjun, ids[2]=Neha, ids[3]=Rohan, ids[4]=Ananya, ids[5]=Suresh
        cursor.execute("UPDATE physicians SET supervisor_id = ? WHERE id = ?", (ids[0], ids[3]))
        cursor.execute("UPDATE physicians SET supervisor_id = ? WHERE id = ?", (ids[1], ids[4]))
        cursor.execute("UPDATE physicians SET supervisor_id = ? WHERE id = ?", (ids[2], ids[5]))

    # ── Seed doctor_schedules ─────────────────────────────────────────────────
    schedule_count = cursor.execute("SELECT COUNT(*) FROM doctor_schedules").fetchone()[0]
    if schedule_count == 0:
        doctors = cursor.execute("SELECT id, designation FROM physicians ORDER BY id").fetchall()
        schedules = []
        for doc in doctors:
            doc_id = doc[0]
            designation = doc[1]
            if designation == "senior_consultant":
                # Mon-Fri 09:00-17:00, 30-min slots
                for day in range(5):
                    schedules.append((doc_id, day, "09:00", "17:00", 30))
            elif designation == "junior_doctor":
                # Mon-Sat 08:00-18:00, 30-min slots
                for day in range(6):
                    schedules.append((doc_id, day, "08:00", "18:00", 30))
            else:  # resident
                # Mon-Sun 07:00-19:00, 20-min slots
                for day in range(7):
                    schedules.append((doc_id, day, "07:00", "19:00", 20))

        cursor.executemany(
            """
            INSERT INTO doctor_schedules (doctor_id, day_of_week, start_time, end_time, slot_duration_minutes)
            VALUES (?, ?, ?, ?, ?)
            """,
            schedules,
        )

    # ── Seed patients ─────────────────────────────────────────────────────────
    patient_count = cursor.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    if patient_count == 0:
        physician_ids = [r[0] for r in cursor.execute("SELECT id FROM physicians ORDER BY id").fetchall()]
        cursor.executemany(
            "INSERT INTO patients (name, primary_doctor_id) VALUES (?, ?)",
            [
                ("Rajesh Kumar", physician_ids[0]),
                ("Anita Desai",  physician_ids[1]),
                ("Vikram Singh", physician_ids[2]),
                ("Meera Patel",  physician_ids[0]),
                ("Sanjay Gupta", physician_ids[1]),
            ],
        )

    # ── Seed surgeries ────────────────────────────────────────────────────────
    if cursor.execute("SELECT COUNT(*) FROM surgeries").fetchone()[0] == 0:
        patient_ids = [r[0] for r in cursor.execute("SELECT id FROM patients ORDER BY id").fetchall()]
        cursor.executemany(
            "INSERT INTO surgeries (patient_id, surgery_name, surgery_date, notes) VALUES (?, ?, ?, ?)",
            [
                (patient_ids[0], "Coronary Artery Bypass Graft", "2022-03-15", "Triple bypass, recovery excellent"),
                (patient_ids[0], "Angioplasty",                  "2021-08-20", "Stent placement in LAD artery"),
                (patient_ids[0], "Pacemaker Implantation",       "2023-01-10", "Dual-chamber pacemaker"),
                (patient_ids[1], "Total Knee Replacement",       "2023-06-05", "Left knee, recovery on track"),
                (patient_ids[1], "Arthroscopic Surgery",         "2022-11-12", "Right shoulder rotator cuff repair"),
                (patient_ids[2], "Appendectomy",                 "2023-09-18", "Emergency laparoscopic procedure"),
                (patient_ids[2], "Hernia Repair",                "2021-05-22", "Inguinal hernia, mesh placement"),
                (patient_ids[2], "Tonsillectomy",                "2020-02-14", "Chronic tonsillitis"),
                (patient_ids[3], "Cholecystectomy",              "2023-04-08", "Gallbladder removal, laparoscopic"),
                (patient_ids[3], "Hysterectomy",                 "2022-07-30", "Total abdominal hysterectomy"),
                (patient_ids[4], "Spinal Fusion",                "2023-02-25", "L4-L5 fusion for degenerative disc"),
                (patient_ids[4], "Carpal Tunnel Release",        "2022-09-10", "Right hand, full recovery"),
            ],
        )

    # ── Seed medications ──────────────────────────────────────────────────────
    if cursor.execute("SELECT COUNT(*) FROM medications").fetchone()[0] == 0:
        patient_ids = [r[0] for r in cursor.execute("SELECT id FROM patients ORDER BY id").fetchall()]
        cursor.executemany(
            "INSERT INTO medications (patient_id, medication_name, dosage, frequency, usage_status, notes) VALUES (?,?,?,?,?,?)",
            [
                (patient_ids[0], "Atorvastatin",    "40mg",     "Once daily",       "active",        "Cholesterol management"),
                (patient_ids[0], "Metoprolol",      "50mg",     "Twice daily",      "active",        "Beta-blocker for heart rate"),
                (patient_ids[0], "Aspirin",         "81mg",     "Once daily",       "discontinued",  "Switched to Clopidogrel"),
                (patient_ids[1], "Ibuprofen",       "400mg",    "As needed",        "active",        "Joint pain management"),
                (patient_ids[1], "Calcium Carbonate","500mg",   "Twice daily",      "active",        "Bone health supplement"),
                (patient_ids[1], "Prednisone",      "10mg",     "Once daily",       "paused",        "Paused due to side effects"),
                (patient_ids[2], "Omeprazole",      "20mg",     "Once daily",       "active",        "For acid reflux"),
                (patient_ids[2], "Lisinopril",      "10mg",     "Once daily",       "active",        "Blood pressure control"),
                (patient_ids[3], "Levothyroxine",   "75mcg",    "Once daily",       "active",        "Thyroid hormone replacement"),
                (patient_ids[3], "Vitamin D3",      "2000 IU",  "Once daily",       "active",        "Vitamin D supplementation"),
                (patient_ids[3], "Metformin",       "500mg",    "Twice daily",      "discontinued",  "No longer needed"),
                (patient_ids[4], "Gabapentin",      "300mg",    "Three times daily", "active",       "Neuropathic pain"),
                (patient_ids[4], "Cyclobenzaprine", "10mg",     "At bedtime",       "paused",        "Paused after spinal fusion"),
                (patient_ids[4], "Naproxen",        "500mg",    "Twice daily",      "active",        "Anti-inflammatory"),
            ],
        )

    # ── Seed appointments ─────────────────────────────────────────────────────
    seed_check = cursor.execute(
        "SELECT COUNT(*) FROM appointments WHERE scheduled_for IN ('2024-01-15 10:00:00','2024-01-20 14:30:00','2024-01-25 09:00:00')"
    ).fetchone()[0]
    if seed_check == 0:
        patient_ids  = [r[0] for r in cursor.execute("SELECT id FROM patients ORDER BY id").fetchall()]
        physician_ids = [r[0] for r in cursor.execute("SELECT id FROM physicians ORDER BY id").fetchall()]
        cursor.executemany(
            "INSERT INTO appointments (patient_id, doctor_id, scheduled_for, status, kind) VALUES (?,?,?,?,?)",
            [
                (patient_ids[0], physician_ids[0], "2024-01-15 10:00:00", "completed", "routine"),
                (patient_ids[1], physician_ids[1], "2024-01-20 14:30:00", "booked",    "follow-up"),
                (patient_ids[2], physician_ids[2], "2024-01-25 09:00:00", "cancelled", "urgent"),
            ],
        )

    # ── Seed patient_interactions ─────────────────────────────────────────────
    if cursor.execute(
        "SELECT COUNT(*) FROM patient_interactions WHERE patient_message LIKE 'I have been experiencing chest pain%'"
    ).fetchone()[0] == 0:
        patient_ids  = [r[0] for r in cursor.execute("SELECT id FROM patients ORDER BY id").fetchall()]
        appt_ids     = [r[0] for r in cursor.execute("SELECT id FROM appointments ORDER BY id").fetchall()]
        cursor.executemany(
            """
            INSERT INTO patient_interactions (
                patient_id, patient_message, extracted_symptom, severity, risk,
                decision, agent_response, memory_snapshot, appointment_id,
                review_status, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            [
                (patient_ids[0], "I have been experiencing chest pain and shortness of breath",
                 "chest pain, dyspnea", "high", "high", "urgent_appointment",
                 "Given your cardiac history I've scheduled an urgent appointment with Dr. Priya Mehta.",
                 '{"surgeries":[{"surgery_name":"Pacemaker Implantation"}]}',
                 appt_ids[0] if appt_ids else None, "reviewed", "2024-01-10 08:30:00"),
                (patient_ids[1], "My knee is swelling after the replacement surgery",
                 "post-surgical swelling", "medium", "moderate", "info",
                 "Some swelling is normal. Continue ice and elevation; contact doctor if worsening.",
                 '{"surgeries":[{"surgery_name":"Total Knee Replacement"}]}',
                 None, "new", "2024-01-12 14:15:00"),
                (patient_ids[2], "I have mild stomach discomfort after eating",
                 "dyspepsia", "low", "low", "info",
                 "Symptoms appear mild. Continue Omeprazole and avoid spicy foods.",
                 '{"medications":[{"medication_name":"Omeprazole"}]}',
                 None, "new", "2024-01-14 10:45:00"),
            ],
        )

    connection.commit()
    connection.close()


if __name__ == "__main__":
    setup_database()

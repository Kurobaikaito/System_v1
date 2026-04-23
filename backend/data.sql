CREATE TABLE IF NOT EXISTS doctors (
    id SERIAL PRIMARY KEY,
    doctor_id VARCHAR(50) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    name VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);


CREATE TABLE IF NOT EXISTS measurement_records (
    id SERIAL PRIMARY KEY,
    batch_id VARCHAR(50),
    filename VARCHAR(255),

    statistics JSON,
    measurements JSON,

    overlay_path VARCHAR(255),
    mask_path VARCHAR(255),

    doctor_internal_id INTEGER REFERENCES doctors(id),

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_records_doctor_id ON measurement_records(doctor_internal_id);

CREATE INDEX IF NOT EXISTS idx_records_created_at ON measurement_records(created_at);
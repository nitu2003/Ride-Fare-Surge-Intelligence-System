-- ============================================================
-- Ride Fare Surge Intelligence System
-- Star Schema DDL — MySQL
-- ============================================================
-- Database: ride_fare_surge_dw
-- Schema:   star (dimensions + fact)
-- ============================================================

-- Drop existing tables in dependency order (fact before dimensions)
DROP TABLE IF EXISTS fact_trips;

DROP TABLE IF EXISTS dim_date;

DROP TABLE IF EXISTS dim_time;

DROP TABLE IF EXISTS dim_location;

DROP TABLE IF EXISTS dim_payment_type;

DROP TABLE IF EXISTS dim_ratecode;

-- ============================================================
-- 1. dim_date
-- ============================================================
CREATE TABLE dim_date (
    date_sk INT NOT NULL AUTO_INCREMENT,
    date_id DATE NOT NULL,
    day_of_month TINYINT NOT NULL,
    month_id TINYINT NOT NULL,
    month_name VARCHAR(10) NOT NULL,
    year_id SMALLINT NOT NULL,
    day_of_week TINYINT NOT NULL COMMENT '0=Monday, 6=Sunday',
    day_name VARCHAR(10) NOT NULL,
    is_weekend TINYINT NOT NULL DEFAULT 0,
    is_holiday TINYINT NOT NULL DEFAULT 0,
    week_of_year TINYINT NOT NULL,
    quarter_id TINYINT NOT NULL,
    CONSTRAINT pk_dim_date PRIMARY KEY (date_sk),
    CONSTRAINT uq_dim_date_id UNIQUE (date_id),
    INDEX idx_dim_date_year (year_id),
    INDEX idx_dim_date_month (month_id),
    INDEX idx_dim_date_weekend (is_weekend)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4 COLLATE = utf8mb4_unicode_ci;

-- ============================================================
-- 2. dim_time
-- ============================================================
CREATE TABLE dim_time (
    time_sk INT NOT NULL AUTO_INCREMENT,
    time_id TIME NOT NULL COMMENT 'HH:00:00 — top of each hour',
    hour_of_day TINYINT NOT NULL,
    is_rush_hour TINYINT NOT NULL DEFAULT 0 COMMENT '1 if 7-9 or 16-19',
    time_bucket VARCHAR(20) NOT NULL COMMENT 'Early Morning, Morning, Afternoon, Evening, Night',
    CONSTRAINT pk_dim_time PRIMARY KEY (time_sk),
    CONSTRAINT uq_dim_time_id UNIQUE (time_id),
    INDEX idx_dim_time_hour (hour_of_day)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4 COLLATE = utf8mb4_unicode_ci;

-- ============================================================
-- 3. dim_location
-- ============================================================
CREATE TABLE dim_location (
    location_sk INT NOT NULL AUTO_INCREMENT,
    location_id INT NOT NULL COMMENT 'TLC LocationID',
    borough VARCHAR(50) NOT NULL,
    zone VARCHAR(100) NOT NULL,
    service_zone VARCHAR(50) DEFAULT NULL,
    CONSTRAINT pk_dim_location PRIMARY KEY (location_sk),
    CONSTRAINT uq_dim_location_id UNIQUE (location_id),
    INDEX idx_dim_location_borough (borough),
    INDEX idx_dim_location_zone (zone)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4 COLLATE = utf8mb4_unicode_ci;

-- ============================================================
-- 4. dim_payment_type
-- ============================================================
CREATE TABLE dim_payment_type (
    payment_type_sk TINYINT NOT NULL,
    payment_type_id TINYINT NOT NULL COMMENT 'TLC code: 1=CC, 2=Cash, 3=No charge, 4=Dispute, 5=Unknown, 6=Voided',
    payment_type_name VARCHAR(20) NOT NULL,
    description VARCHAR(100) DEFAULT NULL,
    CONSTRAINT pk_dim_payment_type PRIMARY KEY (payment_type_sk),
    CONSTRAINT uq_dim_payment_type_id UNIQUE (payment_type_id)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4 COLLATE = utf8mb4_unicode_ci;

-- ============================================================
-- 5. dim_ratecode
-- ============================================================
CREATE TABLE dim_ratecode (
    ratecode_sk TINYINT NOT NULL,
    ratecode_id TINYINT NOT NULL COMMENT 'TLC code: 1=Standard, 2=JFK, 3=Newark, 4=NYS, 5=Group, 6=Others',
    ratecode_name VARCHAR(30) NOT NULL,
    description VARCHAR(100) DEFAULT NULL,
    CONSTRAINT pk_dim_ratecode PRIMARY KEY (ratecode_sk),
    CONSTRAINT uq_dim_ratecode_id UNIQUE (ratecode_id)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4 COLLATE = utf8mb4_unicode_ci;

-- ============================================================
-- 6. fact_trips
-- ============================================================
CREATE TABLE fact_trips (
    trip_sk BIGINT NOT NULL AUTO_INCREMENT,
    -- Foreign keys to dimensions
    pickup_date_sk INT NOT NULL,
    dropoff_date_sk INT NOT NULL,
    pickup_time_sk INT NOT NULL,
    dropoff_time_sk INT NOT NULL,
    pu_location_sk INT NOT NULL,
    do_location_sk INT NOT NULL,
    payment_type_sk TINYINT NOT NULL,
    ratecode_sk TINYINT NOT NULL,
    -- Degenerate dimensions
    vendor_id TINYINT NOT NULL COMMENT '1=Creative Mobile, 2=VeriFone',
    passenger_count TINYINT DEFAULT NULL,
    store_and_fwd_flag CHAR(1) DEFAULT NULL COMMENT 'Y/N',
    -- Measures
    trip_distance DECIMAL(8, 2) NOT NULL,
    fare_amount DECIMAL(8, 2) NOT NULL,
    extra DECIMAL(6, 2) DEFAULT 0.00,
    mta_tax DECIMAL(4, 2) DEFAULT 0.00,
    tip_amount DECIMAL(8, 2) DEFAULT 0.00,
    tolls_amount DECIMAL(8, 2) DEFAULT 0.00,
    improvement_surcharge DECIMAL(4, 2) DEFAULT 0.00,
    total_amount DECIMAL(10, 2) NOT NULL,
    congestion_surcharge DECIMAL(6, 2) DEFAULT 0.00,
    airport_fee DECIMAL(6, 2) DEFAULT 0.00,
    trip_duration_minutes DECIMAL(8, 2) DEFAULT NULL,
    trip_speed_mph DECIMAL(6, 2) DEFAULT NULL,
    fare_per_mile DECIMAL(8, 2) DEFAULT NULL,
    fare_per_minute DECIMAL(6, 2) DEFAULT NULL,
    -- Surge simulation columns
    baseline_route_fare DECIMAL(8, 2) DEFAULT NULL,
    surge_multiplier DECIMAL(8, 4) DEFAULT NULL,
    surge_flag TINYINT DEFAULT 0 COMMENT '1 if surge_multiplier > 1.2',
    -- Metadata
    loaded_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_fact_trips PRIMARY KEY (trip_sk),
    -- Foreign keys
    CONSTRAINT fk_trips_pickup_date FOREIGN KEY (pickup_date_sk) REFERENCES dim_date (date_sk),
    CONSTRAINT fk_trips_dropoff_date FOREIGN KEY (dropoff_date_sk) REFERENCES dim_date (date_sk),
    CONSTRAINT fk_trips_pickup_time FOREIGN KEY (pickup_time_sk) REFERENCES dim_time (time_sk),
    CONSTRAINT fk_trips_dropoff_time FOREIGN KEY (dropoff_time_sk) REFERENCES dim_time (time_sk),
    CONSTRAINT fk_trips_pu_location FOREIGN KEY (pu_location_sk) REFERENCES dim_location (location_sk),
    CONSTRAINT fk_trips_do_location FOREIGN KEY (do_location_sk) REFERENCES dim_location (location_sk),
    CONSTRAINT fk_trips_payment_type FOREIGN KEY (payment_type_sk) REFERENCES dim_payment_type (payment_type_sk),
    CONSTRAINT fk_trips_ratecode FOREIGN KEY (ratecode_sk) REFERENCES dim_ratecode (ratecode_sk),
    -- Indexes for analysis patterns
    INDEX idx_fact_pickup_date (pickup_date_sk),
    INDEX idx_fact_dropoff_date (dropoff_date_sk),
    INDEX idx_fact_pickup_time (pickup_time_sk),
    INDEX idx_fact_pu_location (pu_location_sk),
    INDEX idx_fact_do_location (do_location_sk),
    INDEX idx_fact_payment_type (payment_type_sk),
    INDEX idx_fact_ratecode (ratecode_sk),
    INDEX idx_fact_vendor (vendor_id),
    INDEX idx_fact_surge_flag (surge_flag),
    INDEX idx_fact_fare_amount (fare_amount),
    INDEX idx_fact_surge_multiplier (surge_multiplier),
    -- Composite indexes for common query patterns
    INDEX idx_fact_pu_date_surge (
        pu_location_sk,
        pickup_date_sk,
        surge_flag
    ),
    INDEX idx_fact_pu_do_date (
        pu_location_sk,
        do_location_sk,
        pickup_date_sk
    )
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4 COLLATE = utf8mb4_unicode_ci;

-- ============================================================
-- Populate static dimension tables
-- ============================================================

-- dim_payment_type (static reference data)
INSERT IGNORE INTO dim_payment_type (
    payment_type_sk,
    payment_type_id,
    payment_type_name,
    description
)
VALUES (
        1,
        1,
        'Credit Card',
        'Payment by credit card'
    ),
    (
        2,
        2,
        'Cash',
        'Payment by cash'
    ),
    (
        3,
        3,
        'No Charge',
        'No charge (promotional / comped)'
    ),
    (
        4,
        4,
        'Dispute',
        'Payment disputed by passenger'
    ),
    (
        5,
        5,
        'Unknown',
        'Unknown payment method'
    ),
    (
        6,
        6,
        'Voided',
        'Transaction voided'
    );

-- dim_ratecode (static reference data)
INSERT IGNORE INTO dim_ratecode (
    ratecode_sk,
    ratecode_id,
    ratecode_name,
    description
)
VALUES (
        1,
        1,
        'Standard',
        'Standard rate — most trips'
    ),
    (
        2,
        2,
        'JFK',
        'JFK Airport rate'
    ),
    (
        3,
        3,
        'Newark',
        'Newark Airport rate'
    ),
    (
        4,
        4,
        'NYS',
        'Nassau / Westchester County rate'
    ),
    (
        5,
        5,
        'Group',
        'Group ride rate'
    ),
    (
        6,
        6,
        'Others',
        'Other negotiated rates'
    );
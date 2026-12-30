-- 仅在 cases 配置下执行，重复启动保留已有病例和报告。
CREATE TABLE IF NOT EXISTS mri_case (
  id CHAR(32) PRIMARY KEY,
  alias VARCHAR(64) NOT NULL,
  notes VARCHAR(500) NOT NULL DEFAULT '',
  state VARCHAR(16) NOT NULL DEFAULT 'EMPTY',
  latest_scan CHAR(32),
  archived BOOLEAN NOT NULL DEFAULT FALSE,
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
  INDEX case_list (archived,updated_at)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS mri_scan (
  id CHAR(32) PRIMARY KEY,
  case_id CHAR(32) NOT NULL,
  image_path VARCHAR(160) NOT NULL,
  mask_path VARCHAR(160),
  size_bytes BIGINT NOT NULL,
  state VARCHAR(16) NOT NULL DEFAULT 'QUEUED',
  job_id CHAR(32),
  completed INT NOT NULL DEFAULT 0,
  total INT NOT NULL DEFAULT 0,
  message VARCHAR(255),
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
  FOREIGN KEY (case_id) REFERENCES mri_case(id),
  INDEX scan_queue (state,created_at)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS mri_report (
  scan_id CHAR(32) PRIMARY KEY,
  model VARCHAR(48) NOT NULL,
  epoch INT NOT NULL,
  threshold DOUBLE NOT NULL,
  foreground BIGINT NOT NULL,
  positive_slices INT NOT NULL,
  peak_z INT NOT NULL,
  peak_pixels INT NOT NULL,
  seconds DOUBLE NOT NULL,
  reference_state VARCHAR(12) NOT NULL,
  dice DOUBLE,
  iou DOUBLE,
  conclusion VARCHAR(512) NOT NULL,
  review VARCHAR(1000) NOT NULL DEFAULT '',
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
  FOREIGN KEY (scan_id) REFERENCES mri_scan(id)
) ENGINE=InnoDB;

-- 新检查的参考对照独立扩展，已有报告的 Dice、IoU 和复核记录保持原样。
CREATE TABLE IF NOT EXISTS mri_report_overlap (
  scan_id CHAR(32) PRIMARY KEY,
  reference_source VARCHAR(12) NOT NULL,
  reference_voxels BIGINT,
  overlap_voxels BIGINT,
  FOREIGN KEY (scan_id) REFERENCES mri_report(scan_id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS mri_dicom (
  scan_id CHAR(32) PRIMARY KEY,
  case_id CHAR(32) NOT NULL,
  study_key CHAR(64) NOT NULL,
  patient_key CHAR(64) NOT NULL,
  UNIQUE KEY study_in_case (case_id,study_key),
  FOREIGN KEY (scan_id) REFERENCES mri_scan(id),
  FOREIGN KEY (case_id) REFERENCES mri_case(id)
) ENGINE=InnoDB;

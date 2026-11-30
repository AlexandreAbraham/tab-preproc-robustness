from neuralk_foundry_ce.datasets import DownloadDataConfig
from dataclasses import dataclass
from pathlib import Path
import subprocess


@dataclass
class DataConfig(DownloadDataConfig):
    name: str = "spotify-complete-batch1"
    task: str = "classification"
    target: str = "track_genre"

    # local filename once downloaded
    file_name: str = "spotify_complete.parquet"

    # GCS source (to be customized)
    gcs_uri: str = "gs://tabbench/preprocessing_studies/spotify_complete.parquet"

    def download_data(self, target_folder: Path):
        """
        Download dataset from GCS to target_folder.
        """
        target_path = target_folder / self.file_name

        cmd = [
            "gsutil",
            "-m",
            "cp",
            self.gcs_uri,
            str(target_path),
        ]

        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"Failed to download dataset {self.name} from GCS"
            ) from e

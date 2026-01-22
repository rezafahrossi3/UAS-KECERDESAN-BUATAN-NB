import pandas as pd
from pathlib import Path

class DataLoader:
    def __init__(self, data_path: str):
        """
        data_path : lokasi file dataset (csv)
        """
        self.data_path = Path(data_path)

    def load_data(self) -> pd.DataFrame:
        """
        Membaca dataset CSV dan mengembalikan DataFrame
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"File tidak ditemukan: {self.data_path}")

        df = pd.read_csv(self.data_path)

        # INFO DEBUG (boleh dihapus jika sudah yakin)
        print("Dataset berhasil dimuat")
        print("Jumlah data :", df.shape[0])
        print("Jumlah fitur:", df.shape[1])
        print("Kolom       :", list(df.columns))

        return df

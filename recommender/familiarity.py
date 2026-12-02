"""Full-history attribute matches for Stage 1 candidates."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch


ATTRIBUTE_COLUMNS = {
    "brand": "brand",
    "category": "product_category",
    "business_line": "business_line",
    "family": "product_family",
}
BASE_FAMILIARITY_FIELDS = ("brand", "category", "business_line")


class FamiliarityStore:
    """Look up whether a customer's first purchase of an attribute predates the query."""

    def __init__(
        self, history: pd.DataFrame, catalogue: pd.DataFrame, product_ids: Sequence[str], fields: Sequence[str],
    ):
        self.fields = tuple(fields)
        if not self.fields or len(set(self.fields)) != len(self.fields) or not set(self.fields) <= ATTRIBUTE_COLUMNS.keys():
            raise ValueError("Select distinct familiarity fields from brand, category, business line and family.")
        columns = [ATTRIBUTE_COLUMNS[field] for field in self.fields]
        attrs = catalogue.set_index("product_id")[columns].astype("string")
        attrs.index = attrs.index.astype(str)
        self.candidate_attributes = attrs.reindex(product_ids)
        events = history[["customer_id", "product_id", "purchase_date"]].copy()
        events[["customer_id", "product_id"]] = events[["customer_id", "product_id"]].astype(str)
        events["purchase_date"] = pd.to_datetime(events["purchase_date"], format="mixed").dt.normalize()
        events = events.join(attrs, on="product_id", validate="many_to_one")
        self.first_purchase = {
            col: events.groupby(["customer_id", col], observed=True)["purchase_date"].min().unstack()
            for col in columns
        }
        # Pre-index candidate columns and customer rows once into dense datetime64[D] tables
        # (with a trailing NaT sentinel row for unknown customers) so `batch_features` avoids
        # repeated pandas DataFrame.reindex overhead while remaining bit-for-bit identical.
        self._fast_tables: dict[str, tuple[dict[str, int], np.ndarray, int]] = {}
        n_cands = len(self.candidate_attributes)
        for col in columns:
            fp_df = self.first_purchase[col]
            col_mat = fp_df.reindex(columns=self.candidate_attributes[col]).to_numpy(dtype="datetime64[D]")
            n_known = col_mat.shape[0]
            table = np.full((n_known + 1, n_cands), np.datetime64("NaT", "D"), dtype="datetime64[D]")
            if n_known > 0 and n_cands > 0:
                table[:n_known] = col_mat
            cust_map = {str(cid): idx for idx, cid in enumerate(fp_df.index)}
            self._fast_tables[col] = (cust_map, table, n_known)

    def batch_features(self, customer_ids: Sequence[str], as_of_dates: Sequence[object]) -> torch.Tensor:
        if len(customer_ids) != len(as_of_dates):
            raise ValueError("Familiarity requires one customer and date per query.")
        dates = pd.to_datetime(list(as_of_dates), format="mixed").to_numpy(dtype="datetime64[D]")
        if np.isnat(dates).any():
            raise ValueError("Familiarity requires valid scoring dates.")
        customers = [str(customer) for customer in customer_ids]
        n_q = len(customers)
        columns = []
        for col in self.candidate_attributes:
            cust_map, table, unk_idx = self._fast_tables[col]
            row_idx = np.fromiter((cust_map.get(c, unk_idx) for c in customers), dtype=np.int64, count=n_q)
            columns.append(table[row_idx] < dates[:, None])
        return torch.from_numpy(np.stack(columns, axis=-1))

import etape2_kmeans_optimal
import etape3_gmm_dbscan
from etape1_preparation_donnees import prepare_customer_data


def test_kmeans(tmp_path, monkeypatch):
    monkeypatch.setattr(etape2_kmeans_optimal, "FIGURES", tmp_path)
    _, X_scaled, _ = prepare_customer_data()
    k, labels, _ = etape2_kmeans_optimal.find_optimal_k(X_scaled)
    assert len(set(labels)) == k
    assert (tmp_path / "methode_du_coude.png").exists()


def test_dbscan_retrouve_les_deux_lunes(tmp_path, monkeypatch):
    monkeypatch.setattr(etape3_gmm_dbscan, "FIGURES", tmp_path)
    _, labels = etape3_gmm_dbscan.compare_advanced_clustering()
    assert len(set(labels) - {-1}) == 2

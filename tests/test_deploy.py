import importlib.util
import unittest
from pathlib import Path

K8S = Path(__file__).resolve().parents[1] / "k8s"


@unittest.skipUnless(importlib.util.find_spec("yaml"), "needs pyyaml")
class ManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import yaml
        cls.docs = {}
        for f in sorted(K8S.glob("*.yaml")):
            for d in yaml.safe_load_all(f.read_text()):
                if d:
                    cls.docs[(d["kind"], d.get("metadata", {}).get("name", f.stem))] = d

    def test_kustomization_lists_every_manifest(self):
        listed = set(self.docs[("Kustomization", "kustomization")]["resources"])
        self.assertEqual(listed, {p.name for p in K8S.glob("*.yaml")} - {"kustomization.yaml"})

    def test_hpa_targets_stable_deployment(self):
        hpa = self.docs[("HorizontalPodAutoscaler", "ticket-vision-stable")]["spec"]
        self.assertIn(("Deployment", hpa["scaleTargetRef"]["name"]), self.docs)
        self.assertLess(hpa["minReplicas"], hpa["maxReplicas"])

    def test_canary_route_weights(self):
        refs = self.docs[("HTTPRoute", "ticket-vision")]["spec"]["rules"][0]["backendRefs"]
        self.assertEqual(sum(r["weight"] for r in refs), 100)
        for r in refs:
            self.assertIn(("Service", r["name"]), self.docs)
            self.assertIn(("HealthCheckPolicy", r["name"]), self.docs)

    def test_services_select_their_track(self):
        for track in ("stable", "canary"):
            svc = self.docs[("Service", f"ticket-vision-{track}")]["spec"]["selector"]
            pod = self.docs[("Deployment", f"ticket-vision-{track}")]["spec"]["template"]["metadata"]["labels"]
            self.assertEqual(svc, pod)


if __name__ == "__main__":
    unittest.main()

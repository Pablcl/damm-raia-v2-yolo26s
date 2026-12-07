using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class ConfigurePallet
{
    private const string ScenePath = "Assets/Damm/Pallet.unity";

    [MenuItem("DAMM/Configurar escena de verificación")]
    public static void CreateScene()
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var camera = new GameObject("Fondo", typeof(Camera)).GetComponent<Camera>();
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color32(23, 28, 35, 255);
        camera.cullingMask = 0;
        new GameObject("Visor de verificación", typeof(PalletViewer));
        EditorSceneManager.SaveScene(scene, ScenePath);
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
        PlayerSettings.productName = "DAMM Pallet Vision";
        PlayerSettings.insecureHttpOption = InsecureHttpOption.DevelopmentOnly;
        AssetDatabase.SaveAssets();
    }

    public static void BuildWindows()
    {
        var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
        {
            scenes = new[] { ScenePath },
            target = BuildTarget.StandaloneWindows64,
            locationPathName = "../outputs/unity-windows/PalletVision.exe",
            options = BuildOptions.Development
        });
        if (report.summary.result != UnityEditor.Build.Reporting.BuildResult.Succeeded)
            throw new System.InvalidOperationException(report.summary.result.ToString());
    }
}

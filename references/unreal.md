# The blink in Unreal

This is the way Iman's blink went into a private copy of the game on 30 December 2026 (Unreal 5.8). The import settings, the material and the C++ below ran there. `for_unreal.py` is the general version of the shading step that ran. On Iman it gives the same directions as the file in the game (3474 lid points, .002° apart in the middle, 1.3° at most), and all of them are in the exported FBX. That FBX has not been imported into Unreal yet.

Ask whoever owns the project before anything goes into the live game. Test in a copy first.

## 1. Set the shading of the lids

```bash
"$BL" -b head_blink.blend $F -P "$S/for_unreal.py" -- head.npz head_unreal.blend
```

Without this step Iman had a small dark mark on the shut lid, and only in the running game. Unreal works out the shading of a moved shape by itself: shut direction = your open one + (its own shut one - its own open one). In its own directions every triangle counts the same, big or small. In the squeezed fold of an open lid Blender's directions differ from those, and the difference stays on the shut lid. The step gives the open lids directions that are built Unreal's way. Nothing moves.

Run it last. Every later change of the mesh throws the directions away. Do not judge the FBX by loading it back into Blender: the importer drops the directions of very thin hair tips, the file has them.

## 2. Export as FBX

Select the head and its rig, then in Blender:

```python
bpy.ops.export_scene.fbx(filepath=..., use_selection=True, apply_scale_options='FBX_SCALE_ALL', axis_forward='-Y', axis_up='Z',
    add_leaf_bones=False, bake_anim=False, use_triangles=True, mesh_smooth_type='FACE', use_mesh_modifiers=False, use_tspace=False)
```

`use_mesh_modifiers=False` matters: with modifiers applied, Blender leaves the shapes out.

## 3. Import

| Setting | Value | Why |
|---|---|---|
| Import morph targets | on | the four `eyeBlink...` shapes |
| Normal import method | Import Normals | keeps the directions of step 1 |
| Morph threshold position | .0002 cm | the engine's own .15 mm joins the two walls of the lid fold |
| Colour maps, open and shut | sRGB on | normal and mask maps: sRGB off |
| Material usage | Skeletal Mesh and Morph Targets | otherwise the packaged game shows the grey default material |

Afterwards compare the list of morph targets with the four names.

## 4. Material

Two texture parameters, `Base` (open map) and `BaseShut` (shut map), and a number `Shut` with default 0, joined by a Lerp into Base Color: A = `Base`, B = `BaseShut`, Alpha = `Shut`. One number for both eyes is enough for a blink. A wink needs one per eye and a mask that tells left from right.

## 5. Drive it

`Time` is the game time in seconds. The random part comes from the number of the blink, so nothing has to be stored and a replay blinks at the same moments.

```cpp
// 0 = open, 1 = shut. Down in .08 s, held to .13 s, then eased open. About 17 blinks a minute.
static double LidClosure(double Time)
{
    const auto Begins=[](int32 k){const double s=FMath::Sin(12.9898*k)*43758.5453;return 3.5*k+1.6*(s-FMath::FloorToDouble(s));};
    int32 k=FMath::FloorToInt32(Time/3.5);
    if(Time<Begins(k))--k;
    const double t=Time-Begins(k);
    if(t<=.13){const double s=FMath::Clamp(t/.08,0.,1.);return s*s*(3-2*s);}
    const double u=35*(t-.13);
    return (1+u)*FMath::Exp(-u);
}
```

On a `USkeletalMeshComponent` (this short form was not run here):

```cpp
const float c=LidClosure(Time), h=4*c*(1-c);
Mesh->SetMorphTarget(TEXT("eyeBlinkRight"),c);  Mesh->SetMorphTarget(TEXT("eyeBlinkRightHalf"),h);
Mesh->SetMorphTarget(TEXT("eyeBlinkLeft"),c);   Mesh->SetMorphTarget(TEXT("eyeBlinkLeftHalf"),h);
Lids->SetScalarParameterValue(TEXT("Shut"),c);   // Lids = the dynamic material of the face skin
```

A `UPoseableMeshComponent` has no `SetMorphTarget`. This is what ran in the game:

```cpp
const auto& All=CastChecked<USkeletalMesh>(Skin->GetSkinnedAsset())->GetMorphTargets();
Skin->ActiveMorphTargets.Reset();
Skin->MorphTargetWeights.SetNumZeroed(All.Num());
for(int32 i=0;i<All.Num();++i)
{
    const FString Name=All[i]->GetName();
    const double w=!Name.StartsWith(TEXT("eyeBlink"))?0.:Name.EndsWith(TEXT("Half"))?4*c*(1-c):c;
    Skin->MorphTargetWeights[i]=float(w);
    if(w>1.e-4)Skin->ActiveMorphTargets.Add(All[i].Get(),i);
}
if(Lids)Lids->SetScalarParameterValue("Shut",float(c));
```

Leave the two `Half` shapes out and the eyeball comes through the lid halfway down.

## 6. Look at it in the game

- Add a console variable that holds the lids at a closure, and take stills at 0, .5 and 1 from the front and both sides. A blink is too short to judge from a moving picture.
- Then film it at normal speed, with the lights and exposure of the scene where the character stands.
- Turn off the old blink. A lid bone that still moves adds itself to the shapes.

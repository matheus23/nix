{ goose-desktop, goose-cli }:

let
  backend = goose-cli.overrideAttrs (prev: {
    patches = (prev.patches or [ ]) ++ [
      ./elicitation-backend.patch
      ./preserve-client-prompt-id.patch
      ./models-context-length.patch
      ./gufo-reasoning-effort.patch
      ./gufo-prefill-progress.patch
    ];
    doCheck = true;
    cargoTestFlags = [
      "-p"
      "goose"
      "--lib"
      "--features"
      "scheduler"
      "action_required_manager"
    ];
    postCheck = (prev.postCheck or "") + ''
      cargo test --offline --release -p goose-provider-types --lib prompt_progress
      cargo test --offline --release -p goose-provider-types --lib collect_stream_skips_progress_notifications
      cargo test --offline --release -p goose-providers --lib sanitize_sets_return_progress_for_gufo_and_llama_providers
    '';
  });
in
(goose-desktop.override { goose-cli = backend; }).overrideAttrs (prev: {
  patches = (prev.patches or [ ]) ++ [
    ./sidebar-and-menu.patch
    ./center-chat-column.patch
    ./bounded-thinking.patch
    ./readable-permissions.patch
    ./elicitation-desktop.patch
    ./elicitation-choice-buttons.patch
    ./reconcile-user-message-echoes.patch
    ./gufo-prefill-progress-desktop.patch
  ];

  postBuild = (prev.postBuild or "") + ''
    pnpm --dir desktop run typecheck
    pnpm --dir desktop exec vitest run src/acp/__tests__/elicitationRequests.test.ts src/components/ui/JsonSchemaForm.test.tsx src/components/LoadingGoose.test.tsx src/acp/__tests__/localMessageEcho.test.ts src/acp/__tests__/sessionNotificationAdapter.test.ts src/acp/__tests__/chatSessionStore.test.ts src/acp/__tests__/prompt.test.ts
  '';

  postFixup = (prev.postFixup or "") + ''
    ln -s ${backend}/bin/goose "$out/bin/goose"
    # Native Wayland windows identify as "goose"; GNOME matches that against
    # the desktop filename, not just StartupWMClass (which covers X11).
    mv "$out/share/applications/goose-desktop.desktop" \
      "$out/share/applications/goose.desktop"
    substituteInPlace "$out/share/applications/goose.desktop" \
      --replace-fail "Exec=goose-desktop" "Exec=$out/bin/goose-desktop" \
      --replace-fail "Icon=goose-desktop" \
        "Icon=$out/share/icons/hicolor/scalable/apps/goose-desktop.svg"
  '';
})

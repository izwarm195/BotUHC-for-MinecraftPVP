package org.pvpbot.command;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.context.CommandContext;
import com.mojang.brigadier.suggestion.SuggestionProvider;
import net.minecraft.server.command.CommandManager;
import net.minecraft.server.command.ServerCommandSource;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.text.Text;
import org.pvpbot.bot.BotRegistry;
import org.pvpbot.bot.NeuralBridge;

import java.util.Locale;

/**
 * {@code /pvpbot} command tree:
 * <pre>
 *   /pvpbot spawn &lt;name&gt;                spawn a Carpet fake player and track it
 *   /pvpbot adopt &lt;name&gt;                track an already-online player
 *   /pvpbot neural &lt;bot&gt; [port]         hand the bot to the Python policy (default port 25598)
 *   /pvpbot neural &lt;bot&gt; reset          start a new episode (clears the policy context)
 *   /pvpbot neural &lt;bot&gt; stop           pause neural control and release inputs
 *   /pvpbot remove &lt;name&gt;               clear and kill a bot
 *   /pvpbot removeall                   remove every tracked bot
 *   /pvpbot list                        list tracked bots
 * </pre>
 */
public final class PvpBotCommand {
    private static final int DEFAULT_NEURAL_PORT = 25598;

    private PvpBotCommand() {
    }

    private static final SuggestionProvider<ServerCommandSource> BOT_SUGGESTIONS = (ctx, builder) -> {
        String remaining = builder.getRemaining().toLowerCase(Locale.ROOT);
        for (String bot : BotRegistry.getAllBots()) {
            if (bot.toLowerCase(Locale.ROOT).contains(remaining)) {
                builder.suggest(bot);
            }
        }
        return builder.buildFuture();
    };

    public static void register(CommandDispatcher<ServerCommandSource> dispatcher) {
        dispatcher.register(CommandManager.literal("pvpbot")
                .requires(source -> true)
                .executes(PvpBotCommand::help)
                .then(CommandManager.literal("spawn")
                        .then(CommandManager.argument("name", StringArgumentType.word())
                                .executes(PvpBotCommand::spawn)))
                .then(CommandManager.literal("adopt")
                        .then(CommandManager.argument("name", StringArgumentType.word())
                                .executes(PvpBotCommand::adopt)))
                .then(CommandManager.literal("neural")
                        .then(CommandManager.argument("botname", StringArgumentType.word())
                                .suggests(BOT_SUGGESTIONS)
                                .executes(ctx -> neural(ctx, DEFAULT_NEURAL_PORT))
                                .then(CommandManager.literal("stop").executes(PvpBotCommand::neuralStop))
                                .then(CommandManager.literal("reset").executes(PvpBotCommand::neuralReset))
                                .then(CommandManager.argument("port", IntegerArgumentType.integer(1, 65535))
                                        .executes(ctx -> neural(ctx, IntegerArgumentType.getInteger(ctx, "port"))))))
                .then(CommandManager.literal("remove")
                        .then(CommandManager.argument("name", StringArgumentType.word())
                                .suggests(BOT_SUGGESTIONS)
                                .executes(PvpBotCommand::remove)))
                .then(CommandManager.literal("removeall")
                        .executes(PvpBotCommand::removeAll))
                .then(CommandManager.literal("list")
                        .executes(PvpBotCommand::list)));
    }

    private static int help(CommandContext<ServerCommandSource> ctx) {
        ServerCommandSource source = ctx.getSource();
        source.sendFeedback(() -> Text.literal("PVP Bot commands:"), false);
        source.sendFeedback(() -> Text.literal("/pvpbot spawn <name> - spawn a bot"), false);
        source.sendFeedback(() -> Text.literal("/pvpbot adopt <name> - track an existing player"), false);
        source.sendFeedback(() -> Text.literal("/pvpbot neural <bot> [port|reset|stop] - neural control"), false);
        source.sendFeedback(() -> Text.literal("/pvpbot remove <name> | removeall | list"), false);
        return 1;
    }

    private static int spawn(CommandContext<ServerCommandSource> ctx) {
        ServerCommandSource source = ctx.getSource();
        String botName = StringArgumentType.getString(ctx, "name");
        var server = source.getServer();
        ServerPlayerEntity existing = server.getPlayerManager().getPlayer(botName);
        if (existing != null && !BotRegistry.isTracked(botName)) {
            source.sendError(Text.literal("Cannot create bot '" + botName + "': a real player with this name is online"));
            return 0;
        }
        if (BotRegistry.spawn(server, botName, source)) {
            source.sendFeedback(() -> Text.literal("Spawned bot '" + botName + "'"), true);
            return 1;
        }
        source.sendError(Text.literal("Failed to spawn bot '" + botName + "' (already exists or name is taken)"));
        return 0;
    }

    private static int adopt(CommandContext<ServerCommandSource> ctx) {
        ServerCommandSource source = ctx.getSource();
        String name = StringArgumentType.getString(ctx, "name");
        if (source.getServer().getPlayerManager().getPlayer(name) == null) {
            source.sendError(Text.literal("No online player named '" + name + "'"));
            return 0;
        }
        BotRegistry.adopt(name);
        source.sendFeedback(() -> Text.literal("Adopted '" + name + "'"), true);
        return 1;
    }

    private static int neural(CommandContext<ServerCommandSource> ctx, int port) {
        ServerCommandSource source = ctx.getSource();
        String botName = StringArgumentType.getString(ctx, "botname");
        NeuralBridge.enable(botName, port);
        source.sendFeedback(() -> Text.literal("Neural control enabled for '" + botName
                + "' (python 127.0.0.1:" + port + ")"), true);
        return 1;
    }

    private static int neuralStop(CommandContext<ServerCommandSource> ctx) {
        ServerCommandSource source = ctx.getSource();
        String botName = StringArgumentType.getString(ctx, "botname");
        NeuralBridge.pause(botName, source.getServer());
        source.sendFeedback(() -> Text.literal("Neural control paused for '" + botName + "'"), true);
        return 1;
    }

    private static int neuralReset(CommandContext<ServerCommandSource> ctx) {
        ServerCommandSource source = ctx.getSource();
        String botName = StringArgumentType.getString(ctx, "botname");
        NeuralBridge.reset(botName, source.getServer());
        source.sendFeedback(() -> Text.literal("Neural episode reset requested for '" + botName + "'"), true);
        return 1;
    }

    private static int remove(CommandContext<ServerCommandSource> ctx) {
        ServerCommandSource source = ctx.getSource();
        String name = StringArgumentType.getString(ctx, "name");
        if (BotRegistry.remove(source.getServer(), name, source)) {
            source.sendFeedback(() -> Text.literal("Removed bot '" + name + "'"), true);
            return 1;
        }
        source.sendError(Text.literal("Bot '" + name + "' not found"));
        return 0;
    }

    private static int removeAll(CommandContext<ServerCommandSource> ctx) {
        ServerCommandSource source = ctx.getSource();
        int count = BotRegistry.removeAll(source.getServer(), source);
        source.sendFeedback(() -> Text.literal("Removed " + count + " bots"), true);
        return count;
    }

    private static int list(CommandContext<ServerCommandSource> ctx) {
        ServerCommandSource source = ctx.getSource();
        var bots = BotRegistry.getAllBots();
        if (bots.isEmpty()) {
            source.sendFeedback(() -> Text.literal("No bots tracked"), false);
            return 0;
        }
        source.sendFeedback(() -> Text.literal("Bots (" + bots.size() + "): " + String.join(", ", bots)), false);
        return bots.size();
    }
}
